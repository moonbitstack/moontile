// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Re-export the unified `@layout.Refused` error type for kernel APIs.
pub using @layout {type Refused}

///|
/// Re-export the unified `@layout.TileConfig` configuration for kernel APIs.
pub using @layout {type TileConfig}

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
/// Associative scan binary operator kinds for Blelloch / SSM parallel scans.
#derive(Eq, @debug.Debug)
pub(all) enum ScanOp {
  Add
  Mul
  Max
  Min
  /// First-order linear recurrence affine pair `(a_t, b_t) o (a_{t-1}, b_{t-1})`.
  Affine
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
  /// FlashAttention-3 online rescaling with optional ALiBi bias, Paged-KV table, and FP8 block scaling.
  FlashAttn3(
    seq_len~ : Int32,
    head_dim~ : Int32,
    causal~ : Bool,
    q_heads~ : Int32,
    kv_heads~ : Int32,
    window~ : Int32,
    alibi_slope~ : Double,
    page_size~ : Int32,
    paged_kv~ : Bool,
    fp8_scale~ : Double,
  )
  /// Rotary position embedding applied to `(2k, 2k+1)` pairs along `head_dim`.
  Rope(seq_len~ : Int32, head_dim~ : Int32, theta~ : Double)
  /// Numerically stable row-wise softmax over `rows × cols`.
  Softmax(rows~ : Int32, cols~ : Int32)
  /// Dequantization-fused GEMM with group-wise quantized weights (`Int4`/`Int8`/`Fp4`/`Fp8`/`MX`).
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
  /// Parallel associative prefix scan over `rows × cols`.
  AssocScan(rows~ : Int32, cols~ : Int32, scan_op~ : ScanOp)
  /// Chunked state-space model (Mamba-2 SSD) linear recurrence scan.
  ChunkSsm(seq_len~ : Int32, state_dim~ : Int32, chunk_size~ : Int32)
  /// Triton-style SPMD block-pointer tile program.
  Program(TileProgram)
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
  /// Short backend identifier (for example `"sim"`, `"cpu"`, or `"wgpu"`).
  fn name(Self) -> String
  /// Execute `spec` over flat double buffers and return the output buffers.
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
