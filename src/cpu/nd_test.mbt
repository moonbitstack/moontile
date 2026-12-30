// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "CpuBackend::execute_nd accepts and returns moonvec NDArray" {
  let cpu = @cpu.CpuBackend::new(threads=2)
  let spec = @kernel.gemm_spec("gemm", m=2, n=2, k=2)
  let a = @moonvec.from_doubles([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @moonvec.from_doubles([5.0, 6.0, 7.0, 8.0], [2, 2])
  let outs = cpu.execute_nd(spec, [a, b])
  assert_eq(outs.length(), 1)
  assert_eq(outs[0].shape(), [2, 2])
  assert_eq(outs[0].to_doubles(), [19.0, 22.0, 43.0, 50.0])
}

///|
test "CpuBackend::execute_nd runs contiguous F32 Gemm directly on MutByteSlice" {
  let cpu = @cpu.CpuBackend::new(threads=2)
  let spec = @kernel.gemm_spec("gemm_f32", m=2, n=2, k=2)
  let a = @moonvec.from_doubles(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@moonvec.F32,
  )
  let b = @moonvec.from_doubles(
    [5.0, 6.0, 7.0, 8.0],
    [2, 2],
    dtype=@moonvec.F32,
  )
  let outs = cpu.execute_nd(spec, [a, b])
  assert_eq(outs.length(), 1)
  assert_eq(outs[0].dtype(), @moonvec.F32)
  assert_eq(outs[0].shape(), [2, 2])
  assert_eq(outs[0].to_doubles(), [19.0, 22.0, 43.0, 50.0])

  let sa = a.as_mut_byte_slice()
  let sb = b.as_mut_byte_slice()
  let dot = @cpu.dot_f32_slice(sa, 0, sb, 0, 4)
  assert_true((dot - 70.0F).abs() < 1.0e-4F)

  let xa = Array::make(64, 1.0F)
  let xb = Array::make(64, 2.0F)
  let mx = @cpu.cpu_mx_dot_f32(xa[:], xb[:], format=@kernel.MxFp8E4M3)
  assert_true((mx - 128.0F).abs() < 1.0F)
}

///|
test "CpuBackend::execute_nd runs contiguous F32 Elementwise directly on MutByteSlice" {
  let cpu = @cpu.CpuBackend::new(threads=2)
  let spec = @kernel.elementwise_spec("relu_f32", @kernel.ElemOp::Relu, 4)
  let x = @moonvec.from_doubles([-2.0, -0.5, 1.5, 3.0], [4], dtype=@moonvec.F32)
  let outs = cpu.execute_nd(spec, [x])
  assert_eq(outs.length(), 1)
  assert_eq(outs[0].dtype(), @moonvec.F32)
  assert_eq(outs[0].shape(), [4])
  assert_eq(outs[0].to_doubles(), [0.0, 0.0, 1.5, 3.0])

  let add_spec = @kernel.elementwise_spec("add_f32", @kernel.ElemOp::Add, 4)
  let y = @moonvec.from_doubles([1.0, 2.0, 3.0, 4.0], [4], dtype=@moonvec.F32)
  let add_out = cpu.execute_nd(add_spec, [x, y])
  assert_eq(add_out[0].dtype(), @moonvec.F32)
  assert_eq(add_out[0].to_doubles(), [-1.0, 1.5, 4.5, 7.0])
}
