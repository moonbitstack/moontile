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
  elementwise_spec,
  flash_attn_spec,
  gemm_spec,
  parse_tile_attr,
  rmsnorm_spec,
}

///|
pub using @sim {type SharedMem, type SimBackend, type SimConfig, type SimTrace}

///|
pub using @cpu {type CpuBackend}

///|
pub using @wgpu {
  type CandidateTiming,
  type TuneResult,
  type WgpuBackend,
  autotune,
  emit_naga,
  emit_spirv,
  emit_wgsl,
}
