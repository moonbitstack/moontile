// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn dtype_max_abs(dtype : TileDType) -> Double {
  match dtype {
    Int4 => 7.0
    Int8 => 127.0
    Fp4E2M1 => 6.0
    F8E4M3 => 448.0
    F8E5M2 => 57344.0
    _ => 1.0
  }
}

///|
/// Quantize `weights` in contiguous groups of `group_size` into `(q_weights, scales)`.
/// Supports `Int4`, `Int8`, `Fp4E2M1`, `F8E4M3`, and `F8E5M2` block-scaled formats.
pub fn quantize_weight_blocks(
  weights : ArrayView[Double],
  dtype : TileDType,
  group_size~ : Int32 = 32,
) -> (Array[Double], Array[Double]) {
  let gs = if group_size < 1 { 1 } else { group_size }
  let n = weights.length()
  let groups = if n == 0 { 0 } else { (n + gs - 1) / gs }
  let q_weights = Array::make(n, 0.0)
  let scales = Array::make(groups, 1.0)
  let max_q = dtype_max_abs(dtype)
  let needs_scale = match dtype {
    F64 | F32 | F16 | Bf16 => false
    _ => true
  }
  for g in 0..<groups {
    let start = g * gs
    let end = if start + gs <= n { start + gs } else { n }
    if !needs_scale {
      scales[g] = 1.0
      for i in start..<end {
        q_weights[i] = quantize_scalar(weights[i], dtype)
      }
      continue
    }
    let mut amax = 0.0
    for i in start..<end {
      let a = weights[i].abs()
      if a > amax {
        amax = a
      }
    }
    let scale = if amax == 0.0 { 1.0 } else { amax / max_q }
    scales[g] = scale
    for i in start..<end {
      q_weights[i] = quantize_scalar(weights[i] / scale, dtype)
    }
  }
  (q_weights, scales)
}

///|
/// Reference dequantization expanding block-scaled `(q_weights, scales)` back
/// to dense `Double` weights.
pub fn dequantize_weight_blocks(
  q_weights : ArrayView[Double],
  scales : ArrayView[Double],
  group_size~ : Int32 = 32,
) -> Array[Double] {
  let gs = if group_size < 1 { 1 } else { group_size }
  let n = q_weights.length()
  let out = Array::make(n, 0.0)
  for i in 0..<n {
    let g = i / gs
    let scale = if g < scales.length() { scales[g] } else { 1.0 }
    out[i] = q_weights[i] * scale
  }
  out
}

///|
/// Pack signed `Int4` values (`[-8, 7]`) two per byte in two's-complement 4-bit lanes.
pub fn pack_int4_tile(values : ArrayView[Double]) -> Bytes {
  let out : Array[Byte] = []
  let n = values.length()
  let mut i = 0
  while i < n {
    let lo = clamp_round(values[i], -8.0, 7.0).to_int() & 0x0f
    let hi = if i + 1 < n {
      clamp_round(values[i + 1], -8.0, 7.0).to_int() & 0x0f
    } else {
      0
    }
    out.push((lo | (hi << 4)).to_byte())
    i = i + 2
  }
  Bytes::from_array(out)
}

///|
/// Unpack `count` signed `Int4` values from bytes packed by `pack_int4_tile`.
pub fn unpack_int4_tile(packed : BytesView, count : Int32) -> Array[Double] {
  let out : Array[Double] = []
  let mut remaining = if count < 0 { 0 } else { count }
  for b in packed {
    if remaining == 0 {
      break
    }
    let raw = b.to_int()
    let lo = raw & 0x0f
    let lo_s = if lo >= 8 { lo - 16 } else { lo }
    out.push(lo_s.to_double())
    remaining = remaining - 1
    if remaining > 0 {
      let hi = (raw >> 4) & 0x0f
      let hi_s = if hi >= 8 { hi - 16 } else { hi }
      out.push(hi_s.to_double())
      remaining = remaining - 1
    }
  }
  out
}

///|
/// Construct a dequantization-fused GEMM kernel specification (`C = A * dequant(B_q, scales)`).
pub fn matmul_quant_spec(
  name : String,
  m~ : Int32,
  n~ : Int32,
  k~ : Int32,
  weight_dtype~ : TileDType = Int4,
  group_size~ : Int32 = 32,
  block_m~ : Int32 = 16,
  block_n~ : Int32 = 16,
  staged~ : Bool = true,
) -> KernelSpec {
  let bm = if block_m <= 0 { 16 } else { block_m }
  let bn = if block_n <= 0 { 16 } else { block_n }
  let gs = if group_size < 1 { 1 } else { group_size }
  let total_w = k * n
  let groups = if total_w <= 0 { 0 } else { (total_w + gs - 1) / gs }
  let tier = if staged {
    Staged(
      block=[bm, bn],
      stages=2,
      shared_bytes=(bm * 16 + 16 * bn) * 4,
      swizzle=None,
    )
  } else {
    Auto(block=[bm, bn])
  }
  {
    name,
    tier,
    op: MatMulQuant(m~, n~, k~, weight_dtype~, group_size=gs),
    inputs: [
      { name: "a", len: m * k, read_only: true, },
      { name: "b_q", len: total_w, read_only: true, },
      { name: "scales", len: groups, read_only: true, },
    ],
    outputs: [{ name: "c", len: m * n, read_only: false, }],
    workgroup: (bm, bn, 1),
  }
}
