// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Construct an elementwise kernel specification.
pub fn elementwise_spec(
  name : String,
  op : ElemOp,
  len : Int32,
  block~ : Int32 = 64,
  staged~ : Bool = false,
) -> KernelSpec {
  let wg = if block <= 0 { 64 } else { block }
  let inputs = match op {
    Add | Sub | Mul | Div =>
      [
        { name: "a", len, read_only: true, },
        { name: "b", len, read_only: true, },
      ]
    Relu | Scale(_) | Fma(_, _) => [{ name: "a", len, read_only: true, }]
  }
  let tier = if staged {
    Staged(block=[wg], stages=2, shared_bytes=wg * 8, swizzle=None)
  } else {
    Auto(block=[wg])
  }
  {
    name,
    tier,
    op: Elementwise(op),
    inputs,
    outputs: [{ name: "out", len, read_only: false, }],
    workgroup: (wg, 1, 1),
  }
}

///|
/// Construct a GEMM (`C = A * B`) kernel specification.
pub fn gemm_spec(
  name : String,
  m~ : Int32,
  n~ : Int32,
  k~ : Int32,
  block_m~ : Int32 = 16,
  block_n~ : Int32 = 16,
  staged~ : Bool = false,
  stages~ : Int32 = 2,
  swizzle? : @layout.Swizzle,
) -> KernelSpec {
  let bm = if block_m <= 0 { 16 } else { block_m }
  let bn = if block_n <= 0 { 16 } else { block_n }
  let tier = if staged {
    Staged(
      block=[bm, bn],
      stages~,
      shared_bytes=(bm * 16 + 16 * bn) * 4,
      swizzle~,
    )
  } else {
    Auto(block=[bm, bn])
  }
  {
    name,
    tier,
    op: Gemm(m~, n~, k~),
    inputs: [
      { name: "a", len: m * k, read_only: true, },
      { name: "b", len: k * n, read_only: true, },
    ],
    outputs: [{ name: "c", len: m * n, read_only: false, }],
    workgroup: (bm, bn, 1),
  }
}

///|
/// Construct a row-wise RMSNorm kernel specification.
pub fn rmsnorm_spec(
  name : String,
  rows~ : Int32,
  cols~ : Int32,
  eps~ : Double = 1.0e-5,
  staged~ : Bool = false,
) -> KernelSpec {
  let wg = if cols < 64 { cols } else { 64 }
  let tier = if staged {
    Staged(block=[wg], stages=1, shared_bytes=cols * 4, swizzle=None)
  } else {
    Auto(block=[wg])
  }
  {
    name,
    tier,
    op: RmsNorm(rows~, cols~, eps~),
    inputs: [
      { name: "x", len: rows * cols, read_only: true, },
      { name: "weight", len: cols, read_only: true, },
    ],
    outputs: [{ name: "out", len: rows * cols, read_only: false, }],
    workgroup: (wg, 1, 1),
  }
}

///|
/// Construct a single-channel 2D convolution kernel specification.
pub fn conv2d_spec(
  name : String,
  h~ : Int32,
  w~ : Int32,
  kh~ : Int32,
  kw~ : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  staged~ : Bool = false,
) -> KernelSpec {
  let out_h = (h + 2 * pad - kh) / stride + 1
  let out_w = (w + 2 * pad - kw) / stride + 1
  let tier = if staged {
    Staged(block=[8, 8], stages=2, shared_bytes=8 * 8 * 4, swizzle=None)
  } else {
    Auto(block=[8, 8])
  }
  {
    name,
    tier,
    op: Conv2d(h~, w~, kh~, kw~, stride~, pad~),
    inputs: [
      { name: "input", len: h * w, read_only: true, },
      { name: "kernel", len: kh * kw, read_only: true, },
    ],
    outputs: [{ name: "out", len: out_h * out_w, read_only: false, }],
    workgroup: (8, 8, 1),
  }
}

///|
/// Construct a FlashAttention (`softmax(Q * K^T / sqrt(d)) * V`) kernel specification.
/// Emits `FlashAttn` when all extended flags are defaults, otherwise emits
/// `FlashAttnEx` with causal masking, grouped-query heads, and optional sliding window.
pub fn flash_attn_spec(
  name : String,
  seq_len~ : Int32,
  head_dim~ : Int32,
  staged~ : Bool = true,
  causal~ : Bool = false,
  q_heads~ : Int32 = 1,
  kv_heads~ : Int32 = 1,
  window~ : Int32 = 0,
) -> KernelSpec {
  let wg = ceil_div(seq_len, 1)
  let block_s = if wg < 16 { wg } else { 16 }
  let qh = if q_heads < 1 { 1 } else { q_heads }
  let kvh = if kv_heads < 1 { 1 } else { kv_heads }
  let is_extended = causal || qh > 1 || kvh > 1 || window > 0
  let op : TileOp = if is_extended {
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads=qh, kv_heads=kvh, window~)
  } else {
    FlashAttn(seq_len~, head_dim~)
  }
  let tier = if staged {
    Staged(
      block=[block_s, head_dim],
      stages=2,
      shared_bytes=block_s * head_dim * 8,
      swizzle=None,
    )
  } else {
    Auto(block=[block_s, head_dim])
  }
  {
    name,
    tier,
    op,
    inputs: [
      { name: "q", len: qh * seq_len * head_dim, read_only: true, },
      { name: "k", len: kvh * seq_len * head_dim, read_only: true, },
      { name: "v", len: kvh * seq_len * head_dim, read_only: true, },
    ],
    outputs: [{ name: "out", len: qh * seq_len * head_dim, read_only: false, }],
    workgroup: (block_s, 1, 1),
  }
}

///|
/// Construct a FlashAttention-3 specification with online rescaling softmax,
/// causal masking, sliding window, GQA/MQA, ALiBi slope, optional `PagedKv`
/// physical block table indirect addressing, and FP8 block scaling.
///
/// When `paged_kv` is `true`, a 4th input buffer `"page_table"` of length
/// `ceil_div(seq_len, page_size)` maps logical KV block index to physical block index.
pub fn flash_attn3_spec(
  name : String,
  seq_len~ : Int32,
  head_dim~ : Int32,
  causal~ : Bool = false,
  q_heads~ : Int32 = 1,
  kv_heads~ : Int32 = 1,
  window~ : Int32 = 0,
  alibi_slope~ : Double = 0.0,
  page_size~ : Int32 = 16,
  paged_kv~ : Bool = false,
  fp8_scale~ : Double = 1.0,
  staged~ : Bool = true,
) -> KernelSpec {
  let wg = ceil_div(seq_len, 1)
  let block_s = if wg < 16 { wg } else { 16 }
  let qh = if q_heads < 1 { 1 } else { q_heads }
  let kvh = if kv_heads < 1 { 1 } else { kv_heads }
  let ps = if page_size < 1 { 16 } else { page_size }
  let sc = if fp8_scale <= 0.0 { 1.0 } else { fp8_scale }
  let inputs : Array[BufferDesc] = [
    { name: "q", len: qh * seq_len * head_dim, read_only: true, },
    { name: "k", len: kvh * seq_len * head_dim, read_only: true, },
    { name: "v", len: kvh * seq_len * head_dim, read_only: true, },
  ]
  if paged_kv {
    inputs.push({
      name: "page_table",
      len: ceil_div(seq_len, ps),
      read_only: true,
    })
  }
  let tier = if staged {
    Staged(
      block=[block_s, head_dim],
      stages=2,
      shared_bytes=block_s * head_dim * 8,
      swizzle=None,
    )
  } else {
    Auto(block=[block_s, head_dim])
  }
  {
    name,
    tier,
    op: FlashAttn3(
      seq_len~,
      head_dim~,
      causal~,
      q_heads=qh,
      kv_heads=kvh,
      window~,
      alibi_slope~,
      page_size=ps,
      paged_kv~,
      fp8_scale=sc,
    ),
    inputs,
    outputs: [{ name: "out", len: qh * seq_len * head_dim, read_only: false, }],
    workgroup: (block_s, 1, 1),
  }
}

///|
/// Construct a rotary position embedding (RoPE) kernel specification.
pub fn rope_spec(
  name : String,
  seq_len~ : Int32,
  head_dim~ : Int32,
  theta~ : Double = 10000.0,
  staged~ : Bool = false,
) -> KernelSpec {
  let block_s = if seq_len < 16 {
    if seq_len < 1 {
      1
    } else {
      seq_len
    }
  } else {
    16
  }
  let tier = if staged {
    Staged(
      block=[block_s, head_dim],
      stages=1,
      shared_bytes=block_s * head_dim * 8,
      swizzle=None,
    )
  } else {
    Auto(block=[block_s, head_dim])
  }
  let len = seq_len * head_dim
  {
    name,
    tier,
    op: Rope(seq_len~, head_dim~, theta~),
    inputs: [{ name: "x", len, read_only: true, }],
    outputs: [{ name: "out", len, read_only: false, }],
    workgroup: (block_s, 1, 1),
  }
}

///|
/// Construct a numerically stable row-wise softmax kernel specification.
pub fn softmax_spec(
  name : String,
  rows~ : Int32,
  cols~ : Int32,
  staged~ : Bool = true,
) -> KernelSpec {
  let wg = if cols < 1 { 1 } else if cols < 64 { cols } else { 64 }
  let tier = if staged {
    Staged(block=[wg], stages=1, shared_bytes=cols * 8, swizzle=None)
  } else {
    Auto(block=[wg])
  }
  let len = rows * cols
  {
    name,
    tier,
    op: Softmax(rows~, cols~),
    inputs: [{ name: "x", len, read_only: true, }],
    outputs: [{ name: "out", len, read_only: false, }],
    workgroup: (wg, 1, 1),
  }
}
