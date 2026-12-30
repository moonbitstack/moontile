// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Statistics returned from `WgpuBackend::execute_resident`.
#derive(Eq, @debug.Debug)
pub(all) struct ResidentStats {
  /// Number of host-to-device or device-to-host bytes copied (always `0` on resident path).
  host_copy_bytes : Int64
  /// Whether the compute pipeline was served from cache.
  pipeline_cache_hit : Bool
}

///|
/// WebGPU / Vulkan compute execution backend backed by `moonwgpu` with
/// cached compute pipelines, a `StagingBelt` upload ring, and zero-host-copy
/// `SharedBufferHandle` resident execution.
pub struct WgpuBackend {
  device : @moonwgpu.Device
  adapter_name : String
  priv pipelines : Map[
    String,
    (@moonwgpu.BindGroupLayout, @moonwgpu.ComputePipeline),
  ]
  priv staging : @alloc.StagingBelt
  mut cache_hits : Int32
  mut cache_misses : Int32
}

///|
/// Create a `WgpuBackend` bound to `device`.
pub fn WgpuBackend::new(
  device : @moonwgpu.Device,
  adapter_name~ : String = "moonwgpu",
) -> WgpuBackend {
  {
    device,
    adapter_name,
    pipelines: Map([]),
    staging: @alloc.StagingBelt::new(chunk_size=65536, alignment=256),
    cache_hits: 0,
    cache_misses: 0,
  }
}

///|
/// Number of `ComputePipeline` cache hits observed by this backend.
pub fn WgpuBackend::cache_hits(self : WgpuBackend) -> Int32 {
  self.cache_hits
}

///|
/// Number of `ComputePipeline` cache misses (shader compilations) observed.
pub fn WgpuBackend::cache_misses(self : WgpuBackend) -> Int32 {
  self.cache_misses
}

///|
fn WgpuBackend::pipeline_for(
  self : WgpuBackend,
  spec : @kernel.KernelSpec,
  num_inputs : Int32,
) -> (@moonwgpu.BindGroupLayout, @moonwgpu.ComputePipeline, Bool) raise {
  let key = TuneCache::key_for(self.adapter_name, spec) +
    "|\{spec.workgroup.0}x\{spec.workgroup.1}x\{spec.workgroup.2}|\{num_inputs}"
  match self.pipelines.get(key) {
    Some((bgl, pipeline)) => {
      self.cache_hits = self.cache_hits + 1
      (bgl, pipeline, true)
    }
    None => {
      self.cache_misses = self.cache_misses + 1
      let shader = make_shader_module(self.device, spec)
      let info = shader.get_compilation_info()
      for msg in info.messages {
        if msg.kind == @types.CompilationMessageType::Error {
          raise @kernel.Refused::BackendFailure(msg.message)
        }
      }
      let bgl_entries : Array[@types.BindGroupLayoutEntry] = []
      for i in 0..<num_inputs {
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
      }
      bgl_entries.push(
        @types.BindGroupLayoutEntry::new(
          binding=num_inputs,
          visibility=@types.ShaderStages::compute(),
          kind=@types.BindingLayout::Buffer(
            @types.BufferBindingLayout::new(
              kind=@types.BufferBindingType::Storage,
            ),
          ),
        ),
      )
      let bgl = self.device.create_bind_group_layout(
        descriptor=@types.BindGroupLayoutDescriptor::new(entries=bgl_entries),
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
      self.pipelines[key] = (bgl, pipeline)
      (bgl, pipeline, false)
    }
  }
}

///|
/// Execute `spec` directly over device-resident `@moonwgpu/interop.SharedBufferHandle`
/// inputs and output with zero host-device copies (`host_copy_bytes == 0`).
pub fn WgpuBackend::execute_resident(
  self : WgpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[@interop.SharedBufferHandle],
  output : @interop.SharedBufferHandle,
) -> ResidentStats raise {
  if inputs.length() != spec.inputs.length() {
    raise @kernel.Refused::InvalidSpec(
      "expected \{spec.inputs.length()} inputs, got \{inputs.length()}",
    )
  }
  let (bgl, pipeline, hit) = self.pipeline_for(spec, inputs.length())
  let bg_entries : Array[@types.BindGroupEntry] = []
  for i, h in inputs {
    bg_entries.push(
      @types.BindGroupEntry::new(
        binding=i,
        resource=@types.BindingResource::Buffer(
          @types.BufferBinding::new(
            buffer=h.buffer,
            offset=h.byte_offset.to_int(),
            size=h.byte_length.to_int(),
          ),
        ),
      ),
    )
  }
  bg_entries.push(
    @types.BindGroupEntry::new(
      binding=inputs.length(),
      resource=@types.BindingResource::Buffer(
        @types.BufferBinding::new(
          buffer=output.buffer,
          offset=output.byte_offset.to_int(),
          size=output.byte_length.to_int(),
        ),
      ),
    ),
  )
  let bg = self.device.create_bind_group(
    descriptor=@types.BindGroupDescriptor::new(
      layout=bgl.id(),
      entries=bg_entries,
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
  self.device.queue().submit(command_buffers=[encoder.finish()])
  { host_copy_bytes: 0L, pipeline_cache_hit: hit, }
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
  let (bgl, pipeline, _) = self.pipeline_for(spec, inputs.length())
  let bg_entries : Array[@types.BindGroupEntry] = []

  for i, inp in inputs {
    let data = encode_f32_le(inp)
    ignore(self.staging.reserve(size=data.length()))
    let buf = self.device.create_buffer(
      descriptor=@types.BufferDescriptor::new(
        size=data.length(),
        usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_dst(),
      ),
    )
    self.device.queue().write_buffer(buffer=buf, offset=0, data~)
    bg_entries.push(
      @types.BindGroupEntry::new(
        binding=i,
        resource=@types.BindingResource::Buffer(
          @types.BufferBinding::new(buffer=buf.id(), size=data.length()),
        ),
      ),
    )
  }
  self.staging.finish()
  ignore(self.staging.recall())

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
  bg_entries.push(
    @types.BindGroupEntry::new(
      binding=inputs.length(),
      resource=@types.BindingResource::Buffer(
        @types.BufferBinding::new(buffer=out_buf.id(), size=out_bytes),
      ),
    ),
  )
  let bg = self.device.create_bind_group(
    descriptor=@types.BindGroupDescriptor::new(
      layout=bgl.id(),
      entries=bg_entries,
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
