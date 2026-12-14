// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Timing summary for one autotuned kernel candidate.
pub(all) struct CandidateTiming {
  name : String
  workgroup : (Int32, Int32, Int32)
  elapsed_ns : Int64
  used_timestamp_query : Bool
}

///|
/// Autotuning result across a candidate pool.
pub(all) struct TuneResult {
  best_index : Int32
  best_spec : @kernel.KernelSpec
  adapter_name : String
  timings : Array[CandidateTiming]
}

///|
/// WebGPU / Vulkan compute execution backend backed by `moonwgpu`.
pub struct WgpuBackend {
  device : @moonwgpu.Device
  adapter_name : String
}

///|
/// Create a `WgpuBackend` bound to `device`.
pub fn WgpuBackend::new(
  device : @moonwgpu.Device,
  adapter_name~ : String = "moonwgpu",
) -> WgpuBackend {
  { device, adapter_name, }
}

///|
fn encode_f32_le(values : Array[Double]) -> Bytes {
  let out : Array[Byte] = Array(capacity=values.length() * 4)
  for v in values {
    let bits = Float::from_double(v).reinterpret_as_uint()
    for i in 0..<4 {
      out.push(((bits >> (i * 8)) & 0xFFU).to_byte())
    }
  }
  Bytes::from_array(out)
}

///|
fn decode_f32_le(bytes : Bytes, count : Int32) -> Array[Double] {
  let out = Array::make(count, 0.0)
  for i in 0..<count {
    let base = i * 4
    let bits = bytes[base].to_uint() |
      (bytes[base + 1].to_uint() << 8) |
      (bytes[base + 2].to_uint() << 16) |
      (bytes[base + 3].to_uint() << 24)
    out[i] = Float::reinterpret_from_uint(bits).to_double()
  }
  out
}

///|
fn ceil_div(a : Int32, b : Int32) -> Int32 {
  if b <= 0 || a <= 0 {
    1
  } else {
    (a + b - 1) / b
  }
}

///|
fn entry_name(spec : @kernel.KernelSpec) -> String {
  match spec.tier {
    Raw(wgsl=_, entry~, workgroup=_) => entry
    _ => "main"
  }
}

///|
#cfg(target="native")
fn make_shader_module(
  device : @moonwgpu.Device,
  spec : @kernel.KernelSpec,
) -> @moonwgpu.ShaderModule raise {
  let words = emit_spirv(spec)
  device.create_shader_module(
    descriptor=@types.ShaderModuleDescriptor::spirv(label=spec.name, words~),
  )
}

///|
#cfg(not(target="native"))
fn make_shader_module(
  device : @moonwgpu.Device,
  spec : @kernel.KernelSpec,
) -> @moonwgpu.ShaderModule raise {
  let source = emit_wgsl(spec)
  device.create_shader_module(
    descriptor=@types.ShaderModuleDescriptor::wgsl(label=spec.name, source~),
  )
}

///|
fn dispatch_grid(spec : @kernel.KernelSpec) -> (Int32, Int32, Int32) {
  let wg_x = if spec.workgroup.0 <= 0 { 1 } else { spec.workgroup.0 }
  let wg_y = if spec.workgroup.1 <= 0 { 1 } else { spec.workgroup.1 }
  match spec.op {
    Gemm(m~, n~, k=_) => (ceil_div(n, wg_x), ceil_div(m, wg_y), 1)
    RmsNorm(rows~, cols=_, eps=_) => (ceil_div(rows, wg_x), 1, 1)
    _ => (ceil_div(spec.outputs[0].len, wg_x), 1, 1)
  }
}

///|
pub impl @kernel.TileBackend for WgpuBackend with fn name(_self) {
  "wgpu"
}

///|
pub impl @kernel.TileBackend for WgpuBackend with fn execute(self, spec, inputs) {
  if inputs.length() != spec.inputs.length() {
    raise @kernel.Refused::InvalidSpec(
      "expected \{spec.inputs.length()} inputs, got \{inputs.length()}",
    )
  }
  let shader = make_shader_module(self.device, spec)
  let info = shader.get_compilation_info()
  for msg in info.messages {
    if msg.kind == @types.CompilationMessageType::Error {
      raise @kernel.Refused::BackendFailure(msg.message)
    }
  }

  let bgl_entries : Array[@types.BindGroupLayoutEntry] = []
  let bg_entries : Array[@types.BindGroupEntry] = []

  for i, inp in inputs {
    let data = encode_f32_le(inp)
    let buf = self.device.create_buffer(
      descriptor=@types.BufferDescriptor::new(
        size=data.length(),
        usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_dst(),
      ),
    )
    self.device.queue().write_buffer(buffer=buf, offset=0, data~)
    bgl_entries.push(
      @types.BindGroupLayoutEntry::new(
        binding=i,
        visibility=@types.ShaderStages::compute(),
        kind=@types.BindingLayout::Buffer(
          @types.BufferBindingLayout::new(
            kind=@types.BufferBindingType::ReadOnlyStorage,
          ),
        ),
      ),
    )
    bg_entries.push(
      @types.BindGroupEntry::new(
        binding=i,
        resource=@types.BindingResource::Buffer(
          @types.BufferBinding::new(buffer=buf.id(), size=data.length()),
        ),
      ),
    )
  }

  let out_len = spec.outputs[0].len
  let out_bytes = out_len * 4
  let out_buf = self.device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size=out_bytes,
      usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_src(),
    ),
  )
  let readback = self.device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size=out_bytes,
      usage=@types.BufferUsages::copy_dst() | @types.BufferUsages::map_read(),
    ),
  )
  let out_binding = inputs.length()
  bgl_entries.push(
    @types.BindGroupLayoutEntry::new(
      binding=out_binding,
      visibility=@types.ShaderStages::compute(),
      kind=@types.BindingLayout::Buffer(
        @types.BufferBindingLayout::new(kind=@types.BufferBindingType::Storage),
      ),
    ),
  )
  bg_entries.push(
    @types.BindGroupEntry::new(
      binding=out_binding,
      resource=@types.BindingResource::Buffer(
        @types.BufferBinding::new(buffer=out_buf.id(), size=out_bytes),
      ),
    ),
  )

  let bgl = self.device.create_bind_group_layout(
    descriptor=@types.BindGroupLayoutDescriptor::new(entries=bgl_entries),
  )
  let bg = self.device.create_bind_group(
    descriptor=@types.BindGroupDescriptor::new(
      layout=bgl.id(),
      entries=bg_entries,
    ),
  )
  let layout = self.device.create_pipeline_layout(
    descriptor=@types.PipelineLayoutDescriptor::new(bind_group_layouts=[
      bgl.id(),
    ]),
  )
  let pipeline = self.device.create_compute_pipeline(
    descriptor=@types.ComputePipelineDescriptor::new(
      layout=layout.id(),
      shader=shader.id(),
      entry_point=entry_name(spec),
    ),
  )

  let (gx, gy, gz) = dispatch_grid(spec)
  let encoder = self.device.create_command_encoder(label=spec.name)
  let pass = encoder.begin_compute_pass()
  pass.set_pipeline(pipeline~)
  pass.set_bind_group(index=0, bind_group=bg)
  pass.dispatch_workgroups(
    arguments=@types.DispatchArguments::new(x=gx, y=gy, z=gz),
  )
  pass.end()
  encoder.copy_buffer_to_buffer(
    source=out_buf,
    source_offset=0,
    destination=readback,
    destination_offset=0,
    size=out_bytes,
  )
  self.device.queue().submit(command_buffers=[encoder.finish()])
  readback.map_read()
  let mapped = readback.get_mapped_range()
  readback.unmap()
  [decode_f32_le(mapped, out_len)]
}

///|
pub extend WgpuBackend with @kernel.TileBackend::{name, execute}

///|
/// Benchmark and select the fastest kernel configuration in `candidates`.
pub fn autotune(
  device : @moonwgpu.Device,
  candidates : Array[@kernel.KernelSpec],
  inputs : Array[Array[Double]],
  adapter_name~ : String = "moonwgpu",
  trials~ : Int32 = 2,
  seed~ : UInt64 = 1UL,
) -> TuneResult raise {
  if candidates.is_empty() {
    raise @kernel.Refused::InvalidSpec("autotune requires at least 1 candidate")
  }
  let backend = WgpuBackend::new(device, adapter_name~)
  let has_ts = device.features().contains(@types.FeatureName::TimestampQuery)
  let seed_bytes = FixedArray::make(32, b'\x00')
  for i in 0..<8 {
    seed_bytes[i] = ((seed >> (i * 8)) & 0xFFUL).to_byte()
  }
  let rng = @moonrand.seeded(Bytes::from_array(seed_bytes)[:])
  let n_trials = if trials <= 0 { 1 } else { trials }

  let totals : Array[Int64] = Array::make(candidates.length(), 0L)
  let order : Array[Int32] = Array::makei(candidates.length(), fn(i) { i })
  for _ in 0..<n_trials {
    @moonrand.shuffle(rng, order)
    for idx in order {
      let t0 = @bench.monotonic_clock_start()
      ignore(backend.execute(candidates[idx], inputs))
      let dt = @bench.monotonic_clock_end(t0).to_int64()
      totals[idx] = totals[idx] + dt
    }
  }

  let timings : Array[CandidateTiming] = []
  let mut best_index : Int32 = 0
  let mut best_ns : Int64 = totals[0]
  for i, spec in candidates {
    let avg = totals[i] / n_trials.to_int64()
    if totals[i] < best_ns {
      best_ns = totals[i]
      best_index = i
    }
    timings.push({
      name: spec.name,
      workgroup: spec.workgroup,
      elapsed_ns: avg,
      used_timestamp_query: has_ts,
    })
  }
  { best_index, best_spec: candidates[best_index], adapter_name, timings, }
}
