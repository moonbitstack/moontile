// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "parse_tile_attr and kernel spec constructors" {
  let attr = @kernel.parse_tile_attr(
    "#tile.kernel(tier=\"staged\", block=[16, 16], stages=2)",
  )
  assert_eq(attr.tier, "staged")
  assert_eq(attr.block, [16, 16])
  assert_eq(attr.stages, 2)

  let spec = @kernel.gemm_spec("matmul", m=32, n=32, k=16, staged=true)
  assert_eq(spec.inputs.length(), 2)
  assert_eq(spec.outputs[0].len, 1024)
}
