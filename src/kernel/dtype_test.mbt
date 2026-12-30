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

///|
test "zero-alloc slice pack/unpack roundtrips for Fp4, Int4, and MxBlock" {
  let vals = [0.5, 1.5, -2.0, 3.0, -0.5]
  let fp4_buf = @slice.MutByteSlice::alloc(4)
  assert_eq(@kernel.pack_fp4_into(vals[:], fp4_buf), 3)
  let fp4_out : Array[Double] = []
  assert_eq(@kernel.unpack_fp4_into(fp4_buf, 5, fp4_out), 5)
  assert_eq(fp4_out, vals)

  let ints = [-8.0, -3.0, 0.0, 5.0, 7.0]
  let i4_buf = @slice.MutByteSlice::alloc(4)
  assert_eq(@kernel.pack_int4_into(ints[:], i4_buf), 3)
  let i4_out : Array[Double] = []
  assert_eq(@kernel.unpack_int4_into(i4_buf, 5, i4_out), 5)
  assert_eq(i4_out, ints)

  let f32_vals = Array::make(32, 1.0F)
  let block = @kernel.quantize_mx_block(
    f32_vals[:],
    format=@fp.MxFormat::MxFp8E4M3,
  )
  let mx_buf = @slice.MutByteSlice::alloc(64)
  let written = @kernel.pack_mx_into(block, mx_buf)
  assert_true(written > 0)
  assert_eq(@kernel.TileDType::MxFp4E2M1.bits(), 4)
  assert_eq(@kernel.TileDType::MxFp6E3M2.bits(), 6)
  assert_true(
    @kernel.TileDType::MxFp8E4M3.mx_format() is Some(@fp.MxFormat::MxFp8E4M3),
  )
}
