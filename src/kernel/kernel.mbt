// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Errors raised by kernel specification, simulation, and execution backends.
pub(all) suberror Refused {
  InvalidSpec(String)
  UnsupportedOp(String)
  BackendFailure(String)
  OutOfBounds(String)
  RaceDetected(String)
  BarrierDeadlock(String)
}

///|
/// Memory hierarchy spaces for staged tile kernels.
#derive(Eq, @debug.Debug)
pub(all) enum MemorySpace {
  Global
  Shared
  Fragment
}

///|
/// Elementwise unary/binary operations.
#derive(Eq, @debug.Debug)
pub(all) enum ElemOp {
  Add
  Sub
  Mul
  Div
  Relu
  Scale(Double)
  Fma(Double, Double)
}

///|
/// Parallel reduction kinds.
#derive(Eq, @debug.Debug)
pub(all) enum ReduceKind {
  Sum
  Max
  Min
}

///|
/// Supported tile-level compute operators.
#derive(Eq, @debug.Debug)
pub(all) enum TileOp {
  Elementwise(ElemOp)
  Gemm(m~ : Int32, n~ : Int32, k~ : Int32)
  RmsNorm(rows~ : Int32, cols~ : Int32, eps~ : Double)
  Conv2d(
    h~ : Int32,
    w~ : Int32,
    kh~ : Int32,
    kw~ : Int32,
    stride~ : Int32,
    pad~ : Int32,
  )
  FlashAttn(seq_len~ : Int32, head_dim~ : Int32)
  /// Extended FlashAttention with causal mask, grouped-query attention (GQA), and sliding window.
  FlashAttnEx(
    seq_len~ : Int32,
    head_dim~ : Int32,
    causal~ : Bool,
    q_heads~ : Int32,
    kv_heads~ : Int32,
    window~ : Int32,
  )
  /// Rotary position embedding applied to `(2k, 2k+1)` pairs along `head_dim`.
  Rope(seq_len~ : Int32, head_dim~ : Int32, theta~ : Double)
  /// Numerically stable row-wise softmax over `rows × cols`.
  Softmax(rows~ : Int32, cols~ : Int32)
  /// Dequantization-fused GEMM with group-wise quantized weights (`Int4`/`Int8`/`Fp4`/`Fp8`).
  MatMulQuant(
    m~ : Int32,
    n~ : Int32,
    k~ : Int32,
    weight_dtype~ : TileDType,
    group_size~ : Int32,
  )
  /// Fused gather-via-`index_map` and elementwise map without intermediate buffers.
  Reindex(out_len~ : Int32, index_map~ : Array[Int32], op~ : ElemOp)
  /// Fused gather-via-`index_map`, elementwise map, and row-wise reduction.
  ReindexReduce(
    rows~ : Int32,
    cols~ : Int32,
    index_map~ : Array[Int32],
    op~ : ElemOp,
    reduce~ : ReduceKind,
  )
}

///|
/// Three-tier progressive kernel abstraction.
pub(all) enum KernelTier {
  Auto(block~ : Array[Int32])
  Staged(
    block~ : Array[Int32],
    stages~ : Int32,
    shared_bytes~ : Int32,
    swizzle~ : @layout.Swizzle?,
  )
  Raw(wgsl~ : String, entry~ : String, workgroup~ : (Int32, Int32, Int32))
}

///|
/// Input/output buffer descriptor for a kernel specification.
#derive(Eq, @debug.Debug)
pub(all) struct BufferDesc {
  name : String
  len : Int32
  read_only : Bool
}

///|
/// Complete portable specification of a tile kernel.
pub(all) struct KernelSpec {
  name : String
  tier : KernelTier
  op : TileOp
  inputs : Array[BufferDesc]
  outputs : Array[BufferDesc]
  workgroup : (Int32, Int32, Int32)
}

///|
/// Open backend contract for executing tile kernels across accelerators.
pub(open) trait TileBackend {
  fn name(Self) -> String
  fn execute(Self, KernelSpec, Array[Array[Double]]) -> Array[Array[Double]] raise
}

///|
/// Parsed `#tile.kernel(...)` annotation metadata.
#derive(Eq, @debug.Debug)
pub(all) struct TileAttr {
  tier : String
  block : Array[Int32]
  stages : Int32
}

///|
fn ceil_div(a : Int32, b : Int32) -> Int32 {
  if b <= 0 || a <= 0 {
    1
  } else {
    (a + b - 1) / b
  }
}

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
/// `FlashAttnEx` with causal masking, grouped-query heads (`q_heads` / `kv_heads`),
/// and optional sliding-window restriction.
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

///|
/// Parse a `#tile.kernel(...)` annotation string.
pub fn parse_tile_attr(source : String) -> TileAttr raise Refused {
  let trimmed = source.trim()
  if !trimmed.has_prefix("#tile.kernel(") || !trimmed.has_suffix(")") {
    raise Refused::InvalidSpec(
      "expected `#tile.kernel(...)` annotation, got: " + trimmed.to_owned(),
    )
  }
  let inner = trimmed[13:trimmed.length() - 1].to_owned()
  let mut tier = "auto"
  let block : Array[Int32] = []
  let mut stages : Int32 = 1

  // Parse top-level comma-separated `key=value` pairs (respecting `[...]`).
  let parts : Array[String] = []
  let cur = StringBuilder()
  let mut depth = 0
  for ch in inner {
    if ch == '[' {
      depth = depth + 1
      cur.write_char(ch)
    } else if ch == ']' {
      depth = depth - 1
      cur.write_char(ch)
    } else if ch == ',' && depth == 0 {
      parts.push(cur.to_string().trim().to_owned())
      cur.reset()
    } else {
      cur.write_char(ch)
    }
  }
  let tail = cur.to_string().trim().to_owned()
  if !tail.is_empty() {
    parts.push(tail)
  }

  for part in parts {
    match part.find("=") {
      None =>
        raise Refused::InvalidSpec(
          "expected key=value in #tile.kernel: " + part,
        )
      Some(eq) => {
        let key = part[:eq].trim().to_owned()
        let val = part[eq + 1:].trim().to_owned()
        if key == "tier" {
          tier = val.trim(chars="\"").to_owned()
        } else if key == "stages" {
          stages = @string.parse_int(val) catch {
            _ => raise Refused::InvalidSpec("invalid stages: " + val)
          }
        } else if key == "block" {
          if !val.has_prefix("[") || !val.has_suffix("]") {
            raise Refused::InvalidSpec("invalid block list: " + val)
          }
          let items = val[1:val.length() - 1].to_owned()
          for item in items.split(",") {
            let t = item.trim().to_owned()
            if !t.is_empty() {
              let n = @string.parse_int(t) catch {
                _ => raise Refused::InvalidSpec("invalid block dim: " + t)
              }
              block.push(n)
            }
          }
        }
      }
    }
  }
  if block.is_empty() {
    block.push(16)
  }
  { tier, block, stages, }
}
