// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
    Gemm(m~, n~, k=_) | MatMulQuant(m~, n~, k=_, ..) =>
      (ceil_div(n, wg_x), ceil_div(m, wg_y), 1)
    RmsNorm(rows~, cols=_, eps=_)
    | Softmax(rows~, ..)
    | ReindexReduce(rows~, ..) => (ceil_div(rows, wg_x), 1, 1)
    FlashAttn(seq_len~, ..) | Rope(seq_len~, ..) =>
      (ceil_div(seq_len, 16), 1, 1)
    FlashAttnEx(seq_len~, q_heads~, ..) =>
      (ceil_div(q_heads * seq_len, 16), 1, 1)
    _ => (ceil_div(spec.outputs[0].len, wg_x), 1, 1)
  }
}

///|
fn wgpu_nd_output_shape(
  spec : @kernel.KernelSpec,
  flat_len : Int32,
) -> Array[Int32] {
  match spec.op {
    Gemm(m~, n~, ..) | MatMulQuant(m~, n~, ..) => [m, n]
    RmsNorm(rows~, cols~, ..) | Softmax(rows~, cols~) => [rows, cols]
    FlashAttn(seq_len~, head_dim~) | Rope(seq_len~, head_dim~, ..) =>
      [seq_len, head_dim]
    FlashAttnEx(seq_len~, head_dim~, q_heads~, ..) =>
      [q_heads, seq_len, head_dim]
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) =>
      [(h + 2 * pad - kh) / stride + 1, (w + 2 * pad - kw) / stride + 1]
    Reindex(out_len~, ..) => [out_len]
    ReindexReduce(rows~, ..) => [rows]
    Elementwise(_) => [flat_len]
  }
}

///|
/// Execute `spec` on the WebGPU backend directly over `@moonvec.NDArray`
/// buffers, preserving `F32`/`F64` dtype on output arrays.
pub fn WgpuBackend::execute_nd(
  self : WgpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[@moonvec.NDArray],
) -> Array[@moonvec.NDArray] raise {
  let out_dtype = if !inputs.is_empty() && inputs[0].dtype() == @moonvec.F32 {
    @moonvec.F32
  } else {
    @moonvec.F64
  }
  let raw : Array[Array[Double]] = []
  for nd in inputs {
    raw.push(nd.to_doubles())
  }
  let outs = self.execute(spec, raw)
  let shape = wgpu_nd_output_shape(spec, outs[0].length())
  outs.map(o => @moonvec.from_doubles(o, shape, dtype=out_dtype))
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
