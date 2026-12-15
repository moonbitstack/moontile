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
