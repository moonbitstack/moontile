// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "TileDType quantize_scalar and FP4 pack/unpack use moonnum/fp" {
  assert_eq(@kernel.TileDType::F16.bits(), 16)
  assert_eq(@kernel.TileDType::Bf16.bits(), 16)
  assert_eq(@kernel.TileDType::F8E4M3.bits(), 8)
  assert_eq(@kernel.TileDType::Fp4E2M1.bits(), 4)

  // 1.3 cannot be represented exactly in F16; quantizing must alter it.
  let q16 = @kernel.quantize_scalar(1.3, @kernel.TileDType::F16)
  assert_true(q16 != 1.3)
  assert_true((q16 - 1.3).abs() < 0.002)

  let qbf = @kernel.quantize_scalar(1.3, @kernel.TileDType::Bf16)
  assert_true(qbf != 1.3)

  let q8 = @kernel.quantize_tile([0.5, 1.5, -2.0], @kernel.TileDType::F8E4M3)
  assert_eq(q8, [0.5, 1.5, -2.0])

  let packed = @kernel.pack_fp4_tile([0.5, 1.5, -2.0])
  assert_eq(packed.length(), 2)
  let unpacked = @kernel.unpack_fp4_tile(packed[:], 3)
  assert_eq(unpacked, [0.5, 1.5, -2.0])
}
