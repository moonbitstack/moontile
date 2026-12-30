// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Layout algebra types and operations re-exported from `@layout`.
pub using @layout {
  type Cube,
  type Layout,
  type Refused,
  type Swizzle,
  type SymDim,
  type TileConfig,
  compact,
  complement,
  compose,
  left_inv,
  logical_divide,
  logical_product,
  mode,
  product,
  right_inv,
  tiled_divide,
  tiled_product,
  verify_bank_conflict_free,
  verify_bijective,
  zipped_divide,
}

///|
/// Spatial arrangement types re-exported from `@arrange`.
pub using @arrange {type Arrange, type PadMode}

///|
/// Tile kernel IR, progressive tiers, fusion, scan, and specs re-exported from `@kernel`.
pub using @kernel {
  type BlockPtr,
  type BufferDesc,
  type ElemOp,
  type FusedPlan,
  type GraphOp,
  type KernelSpec,
  type KernelTier,
  type MemorySpace,
  type ReduceKind,
  type ScanOp,
  type TileAttr,
  type TileDType,
  type TileOp,
  type TileProgram,
  type TileStmt,
  trait TileBackend,
  advance,
  assoc_scan_spec,
  chunk_ssm_spec,
  conv2d_spec,
  dequantize_weight_blocks,
  elementwise_spec,
  flash_attn3_spec,
  flash_attn_spec,
  fuse_tile_graph,
  gemm_spec,
  make_block_ptr,
  matmul_quant_spec,
  parse_tile_attr,
  program_id,
  quantize_weight_blocks,
  reindex_reduce_spec,
  reindex_spec,
  rmsnorm_spec,
  rope_spec,
  softmax_spec,
  synthesize_swizzle,
}

///|
/// Deterministic tile simulator types re-exported from `@sim`.
pub using @sim {type SharedMem, type SimBackend, type SimConfig, type SimTrace}

///|
/// Multi-core CPU tile backend re-exported from `@cpu`.
pub using @cpu {type CpuBackend}

///|
/// WebGPU lowering, cooperative matrix, resident execution, and autotuning re-exported from `@wgpu`.
pub using @wgpu {
  type CandidateTiming,
  type CoopMatrixConfig,
  type ResidentStats,
  type TuneCache,
  type TuneResult,
  type WgpuBackend,
  trait TuneRunner,
  autotune,
  autotune_cached,
  emit_naga,
  emit_naga_coop,
  emit_spirv,
  emit_wgsl,
  emit_wgsl_subgroups,
  prune_candidates,
}
