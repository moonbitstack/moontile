// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Element scalar precision supported by `moontile` mixed-precision tiles,
/// backed by `moonnum/fp` IEEE/OCP low-precision types and OCP Microscaling
/// (`MX` v1.0) 32-element shared `Ue8m0` blocks.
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
  /// OCP Microscaling FP8 (E4M3) 32-element block with shared `Ue8m0` scale.
  MxFp8E4M3
  /// OCP Microscaling FP8 (E5M2) 32-element block with shared `Ue8m0` scale.
  MxFp8E5M2
  /// OCP Microscaling FP6 (E3M2) 32-element block with shared `Ue8m0` scale.
  MxFp6E3M2
  /// OCP Microscaling FP4 (E2M1) 32-element block with shared `Ue8m0` scale.
  MxFp4E2M1
  /// OCP Microscaling Int8 32-element block with shared `Ue8m0` scale.
  MxInt8
}

///|
/// Bit width of one scalar element in `TileDType`.
pub fn TileDType::bits(self : TileDType) -> Int32 {
  match self {
    F64 => 64
    F32 => 32
    F16 | Bf16 => 16
    F8E4M3 | F8E5M2 | Int8 | MxFp8E4M3 | MxFp8E5M2 | MxInt8 => 8
    MxFp6E3M2 => 6
    Fp4E2M1 | Int4 | MxFp4E2M1 => 4
  }
}

///|
/// Convert an OCP `MX` `TileDType` variant to its `@moonnum/fp.MxFormat`.
pub fn TileDType::mx_format(self : TileDType) -> @fp.MxFormat? {
  match self {
    MxFp8E4M3 => Some(@fp.MxFormat::MxFp8E4M3)
    MxFp8E5M2 => Some(@fp.MxFormat::MxFp8E5M2)
    MxFp6E3M2 => Some(@fp.MxFormat::MxFp6E3M2)
    MxFp4E2M1 => Some(@fp.MxFormat::MxFp4E2M1)
    MxInt8 => Some(@fp.MxFormat::MxInt8)
    _ => None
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
    F8E4M3 | MxFp8E4M3 => @fp.F8E4M3::of_f64(x).to_f64()
    F8E5M2 | MxFp8E5M2 => @fp.F8E5M2::of_f64(x).to_f64()
    MxFp6E3M2 => clamp_round(x, -28.0, 28.0)
    Fp4E2M1 | MxFp4E2M1 => @fp.Fp4E2M1::of_f64(x).to_f64()
    Int8 | MxInt8 => clamp_round(x, -127.0, 127.0)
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
/// Pack `Fp4E2M1` scalars directly into a mutable byte slice without extra
/// intermediate `Bytes` allocation. Returns the number of bytes written.
pub fn pack_fp4_into(
  values : ArrayView[Double],
  dst : @slice.MutByteSlice,
) -> Int32 raise Refused {
  let n = values.length()
  let needed = (n + 1) / 2
  if dst.length() < needed {
    raise Refused::OutOfBounds(
      "pack_fp4_into dst len \{dst.length()} < \{needed}",
    )
  }
  let mut i = 0
  let mut out_idx = 0
  while i < n {
    let lo = @fp.Fp4E2M1::of_f64(values[i])
    let hi = if i + 1 < n {
      @fp.Fp4E2M1::of_f64(values[i + 1])
    } else {
      @fp.Fp4E2M1::of_f64(0.0)
    }
    dst.put_u8(out_idx, @fp.Fp4E2M1::pack_pair(lo, hi).to_int()) catch {
      _ =>
        raise Refused::OutOfBounds("pack_fp4_into write failed at \{out_idx}")
    }
    i = i + 2
    out_idx = out_idx + 1
  }
  needed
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

///|
/// Pack signed symmetric 4-bit integers (`[-8, 7]`) two per byte into `dst`.
pub fn pack_int4_into(
  values : ArrayView[Double],
  dst : @slice.MutByteSlice,
) -> Int32 raise Refused {
  let n = values.length()
  let needed = (n + 1) / 2
  if dst.length() < needed {
    raise Refused::OutOfBounds(
      "pack_int4_into dst len \{dst.length()} < \{needed}",
    )
  }
  let mut i = 0
  let mut out_idx = 0
  while i < n {
    let lo = clamp_round(values[i], -8.0, 7.0).to_int() & 0x0F
    let hi = if i + 1 < n {
      clamp_round(values[i + 1], -8.0, 7.0).to_int() & 0x0F
    } else {
      0
    }
    dst.put_u8(out_idx, lo | (hi << 4)) catch {
      _ =>
        raise Refused::OutOfBounds("pack_int4_into write failed at \{out_idx}")
    }
    i = i + 2
    out_idx = out_idx + 1
  }
  needed
}

///|
/// Unpack `count` `Fp4E2M1` scalars directly from a `@slice.MutByteSlice`
/// without allocating an intermediate `Bytes` buffer.
pub fn unpack_fp4_into(
  src : @slice.MutByteSlice,
  count : Int32,
  dst : Array[Double],
) -> Int32 raise Refused {
  let n = if count < 0 { 0 } else { count }
  let needed = (n + 1) / 2
  if src.length() < needed {
    raise Refused::OutOfBounds(
      "unpack_fp4_into src len \{src.length()} < \{needed}",
    )
  }
  let mut written = 0
  let mut byte_idx = 0
  while written < n {
    let b = src.get_u8(byte_idx) catch {
      _ =>
        raise Refused::OutOfBounds("unpack_fp4_into read failed at \{byte_idx}")
    }
    let (lo, hi) = @fp.Fp4E2M1::unpack_pair(b.to_byte())
    dst.push(lo.to_f64())
    written = written + 1
    if written < n {
      dst.push(hi.to_f64())
      written = written + 1
    }
    byte_idx = byte_idx + 1
  }
  written
}

///|
/// Unpack `count` signed symmetric 4-bit integers (`[-8, 7]`) directly from a
/// `@slice.MutByteSlice` without allocating an intermediate `Bytes` buffer.
pub fn unpack_int4_into(
  src : @slice.MutByteSlice,
  count : Int32,
  dst : Array[Double],
) -> Int32 raise Refused {
  let n = if count < 0 { 0 } else { count }
  let needed = (n + 1) / 2
  if src.length() < needed {
    raise Refused::OutOfBounds(
      "unpack_int4_into src len \{src.length()} < \{needed}",
    )
  }
  let mut written = 0
  let mut byte_idx = 0
  while written < n {
    let b = src.get_u8(byte_idx) catch {
      _ =>
        raise Refused::OutOfBounds(
          "unpack_int4_into read failed at \{byte_idx}",
        )
    }
    let lo_raw = b & 0x0F
    let lo = if lo_raw >= 8 { lo_raw - 16 } else { lo_raw }
    dst.push(lo.to_double())
    written = written + 1
    if written < n {
      let hi_raw = (b >> 4) & 0x0F
      let hi = if hi_raw >= 8 { hi_raw - 16 } else { hi_raw }
      dst.push(hi.to_double())
      written = written + 1
    }
    byte_idx = byte_idx + 1
  }
  written
}

///|
/// Quantize a 32-element `Float` vector into an OCP Microscaling `@fp.MxBlock`.
pub fn quantize_mx_block(
  values : ArrayView[Float],
  format~ : @fp.MxFormat = @fp.MxFormat::MxFp8E4M3,
) -> @fp.MxBlock raise Refused {
  @fp.mx_quantize_f32(values, format~) catch {
    err => raise Refused::InvalidSpec("mx quantize failed: " + err.to_string())
  }
}

///|
/// Dequantize an OCP Microscaling `@fp.MxBlock` back to 32 `Float` values.
pub fn dequantize_mx_block(block : @fp.MxBlock) -> Array[Float] raise Refused {
  @fp.mx_dequantize_f32(block) catch {
    err =>
      raise Refused::InvalidSpec("mx dequantize failed: " + err.to_string())
  }
}

///|
/// Write an OCP Microscaling `@fp.MxBlock` directly into a mutable byte slice.
pub fn pack_mx_into(
  block : @fp.MxBlock,
  dst : @slice.MutByteSlice,
) -> Int32 raise Refused {
  block.write_into(dst) catch {
    err =>
      raise Refused::OutOfBounds("mx write_into failed: " + err.to_string())
  }
}

///|
/// Compute the dot product of two OCP Microscaling `@fp.MxBlock` blocks.
pub fn mx_dot_block(a : @fp.MxBlock, b : @fp.MxBlock) -> Float raise Refused {
  @fp.mx_dot_f32(a, b) catch {
    err => raise Refused::InvalidSpec("mx dot failed: " + err.to_string())
  }
}
