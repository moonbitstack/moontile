// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "emit_wgsl, emit_spirv, WgpuBackend, and autotune work on Memory HAL" {
  let add_spec = @kernel.elementwise_spec("vec_add", @kernel.Add, 8, block=4)
  let wgsl = @wgpu.emit_wgsl(add_spec)
  assert_true(wgsl.contains("@compute"))
  assert_true(wgsl.contains("@workgroup_size"))

  let spv = @wgpu.emit_spirv(add_spec)
  assert_true(spv.length() >= 20)
  assert_eq(spv.length() % 4, 0)
  assert_eq(spv[0], b'\x03')
  assert_eq(spv[1], b'\x02')
  assert_eq(spv[2], b'\x23')
  assert_eq(spv[3], b'\x07')

  let mem = @memory.Backend::new()
  let device = @moonwgpu.Instance::new(backend=mem)
    .request_adapter()
    .request_device()
  let backend = @wgpu.WgpuBackend::new(device, adapter_name="memory-hal")
  let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let b = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
  let out = backend.execute(add_spec, [a, b])
  assert_eq(out[0].length(), 8)
  assert_eq(backend.cache_misses(), 1)
  assert_eq(backend.cache_hits(), 0)
  ignore(backend.execute(add_spec, [a, b]))
  assert_eq(backend.cache_misses(), 1)
  assert_eq(backend.cache_hits(), 1)

  let buf_a = device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size=32,
      usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_dst(),
    ),
  )
  let buf_b = device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size=32,
      usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_dst(),
    ),
  )
  let buf_out = device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size=32,
      usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_src(),
    ),
  )
  let ha = @interop.SharedBufferHandle::new(
    buffer=buf_a.id(),
    backing=@interop.SharedBacking::MemoryArena(id=1UL),
    byte_offset=0L,
    byte_length=32L,
    usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_dst(),
  )
  let hb = @interop.SharedBufferHandle::new(
    buffer=buf_b.id(),
    backing=@interop.SharedBacking::MemoryArena(id=2UL),
    byte_offset=0L,
    byte_length=32L,
    usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_dst(),
  )
  let ho = @interop.SharedBufferHandle::new(
    buffer=buf_out.id(),
    backing=@interop.SharedBacking::MemoryArena(id=3UL),
    byte_offset=0L,
    byte_length=32L,
    usage=@types.BufferUsages::storage() | @types.BufferUsages::copy_src(),
  )
  let stats = backend.execute_resident(add_spec, [ha, hb], ho)
  assert_eq(stats.host_copy_bytes, 0L)
  assert_true(stats.pipeline_cache_hit)

  let c0 = @kernel.gemm_spec("gemm_4x4", m=4, n=4, k=4, block_m=4, block_n=4)
  let c1 = @kernel.gemm_spec("gemm_8x8", m=4, n=4, k=4, block_m=8, block_n=8)
  let ga = Array::make(16, 1.0)
  let gb = Array::make(16, 2.0)
  let tuned = @wgpu.autotune(device, [c0, c1], [ga, gb], trials=1)
  assert_eq(tuned.timings.length(), 2)
}
