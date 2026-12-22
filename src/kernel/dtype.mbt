// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Element scalar precision supported by `moontile` mixed-precision tiles,
/// backed by `moonnum/fp` IEEE/OCP low-precision types.
#derive(Eq, @debug.Debug)
pub(all) enum TileDType {
  F64
  F32
  F16
  Bf16
  F8E4M3
  F8E5M2
  Fp4E2M1
  /// 8-bit signed symmetric integer quantization (`[-127, 127]`).
  Int8
  /// 4-bit signed symmetric integer quantization (`[-8, 7]`).
  Int4
}

///|
/// Bit width of one scalar element in `TileDType`.
pub fn TileDType::bits(self : TileDType) -> Int32 {
  match self {
    F64 => 64
    F32 => 32
    F16 | Bf16 => 16
    F8E4M3 | F8E5M2 | Int8 => 8
    Fp4E2M1 | Int4 => 4
  }
}

///|
fn clamp_round(x : Double, lo : Double, hi : Double) -> Double {
  let r = x.round()
  if r < lo {
    lo
  } else if r > hi {
    hi
  } else {
    r
  }
}

///|
/// Round-trip quantize a scalar `Double` through the target `TileDType`.
pub fn quantize_scalar(x : Double, dtype : TileDType) -> Double {
  match dtype {
    F64 => x
    F32 => Float::from_double(x).to_double()
    F16 => @fp.F16::of_f64(x).to_f64()
    Bf16 => @fp.Bf16::of_f64(x).to_f64()
    F8E4M3 => @fp.F8E4M3::of_f64(x).to_f64()
    F8E5M2 => @fp.F8E5M2::of_f64(x).to_f64()
    Fp4E2M1 => @fp.Fp4E2M1::of_f64(x).to_f64()
    Int8 => clamp_round(x, -127.0, 127.0)
    Int4 => clamp_round(x, -8.0, 7.0)
  }
}

///|
/// Quantize every element of `values` to `dtype`.
pub fn quantize_tile(
  values : ArrayView[Double],
  dtype : TileDType,
) -> Array[Double] {
  values.map(x => quantize_scalar(x, dtype))
}

///|
/// Pack `Fp4E2M1` scalars two per byte via `@fp.Fp4E2M1::pack_pair`.
pub fn pack_fp4_tile(values : ArrayView[Double]) -> Bytes {
  let buf = Buffer()
  let n = values.length()
  let mut i = 0
  while i < n {
    let lo = @fp.Fp4E2M1::of_f64(values[i])
    let hi = if i + 1 < n {
      @fp.Fp4E2M1::of_f64(values[i + 1])
    } else {
      @fp.Fp4E2M1::of_f64(0.0)
    }
    buf.write_byte(@fp.Fp4E2M1::pack_pair(lo, hi))
    i = i + 2
  }
  buf.contents()
}

///|
/// Unpack `count` `Fp4E2M1` scalars from packed bytes via `@fp.Fp4E2M1::unpack_pair`.
pub fn unpack_fp4_tile(packed : BytesView, count : Int32) -> Array[Double] {
  let out : Array[Double] = []
  let mut remaining = if count < 0 { 0 } else { count }
  for b in packed {
    if remaining == 0 {
      break
    }
    let (lo, hi) = @fp.Fp4E2M1::unpack_pair(b)
    out.push(lo.to_f64())
    remaining = remaining - 1
    if remaining > 0 {
      out.push(hi.to_f64())
      remaining = remaining - 1
    }
  }
  out
}
