// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
pub using @layout {
  type Cube,
  type Layout,
  type Swizzle,
  type SymDim,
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
pub using @arrange {type Arrange, type PadMode}

///|
pub using @kernel {
  type BufferDesc,
  type ElemOp,
  type KernelSpec,
  type KernelTier,
  type MemorySpace,
  type ReduceKind,
  type Refused,
  type TileAttr,
  type TileOp,
  trait TileBackend,
  conv2d_spec,
  dequantize_weight_blocks,
  elementwise_spec,
  flash_attn_spec,
  gemm_spec,
  matmul_quant_spec,
  parse_tile_attr,
  quantize_weight_blocks,
  reindex_reduce_spec,
  reindex_spec,
  rmsnorm_spec,
  rope_spec,
  softmax_spec,
}

///|
pub using @sim {type SharedMem, type SimBackend, type SimConfig, type SimTrace}

///|
pub using @cpu {type CpuBackend}

///|
pub using @wgpu {
  type CandidateTiming,
  type TuneCache,
  type TuneResult,
  type WgpuBackend,
  autotune,
  autotune_cached,
  emit_naga,
  emit_spirv,
  emit_wgsl,
  emit_wgsl_subgroups,
}
