// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "parse_tile_decls and generate_kernel_specs use moonast gen/attr/quote" {
  let src =
    #|#tile.kernel(tier="staged", block="16,16", stages="2")
    #|pub fn gemm_tile() -> Unit {
    #|  ()
    #|}
  let parsed = @kernel.parse_tile_decls("gemm.mbt", src)
  assert_eq(parsed, [
    ("gemm_tile", { tier: "staged", block: [16, 16], stages: 2, }),
  ])
  let generated = @kernel.generate_kernel_specs("gemm.mbt", src)
  assert_true(generated.contains("gemm_tile_tile_attr"))
  assert_true(generated.contains("staged"))
  assert_true(generated.contains("16, 16"))
}
