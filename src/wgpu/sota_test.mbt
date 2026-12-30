// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "wgpu emit_wgsl_subgroups supports two-stage cross-subgroup reduction" {
  let spec = @kernel.rmsnorm_spec("rn", rows=2, cols=64)
  let wgsl32 = @wgpu.emit_wgsl_subgroups(spec, subgroups=true, subgroup_size=32)
  assert_true(wgsl32.contains("enable subgroups;"))
  assert_true(wgsl32.contains("var<workgroup> sg_partials"))
  assert_true(wgsl32.contains("workgroupBarrier()"))
  assert_true(wgsl32.contains("subgroupAdd"))
  let wgsl16 = @wgpu.emit_wgsl_subgroups(spec, subgroups=true, subgroup_size=16)
  assert_true(wgsl16.contains("array<f32, 4>"))
  let wgsl64 = @wgpu.emit_wgsl_subgroups(spec, subgroups=true, subgroup_size=64)
  assert_true(wgsl64.contains("array<f32, 1>"))
}

///|
test "wgpu emit_naga_coop builds coop matrix module or falls back" {
  let spec = @kernel.gemm_spec("mm", m=16, n=16, k=16, staged=true)
  let cfg_hw = { ..@wgpu.CoopMatrixConfig::default(), hardware_coop: true, }
  let m_coop = @wgpu.emit_naga_coop(spec, config=cfg_hw)
  assert_true(m_coop.entry_points.length() == 1)
  let m_fb = @wgpu.emit_naga_coop(spec)
  assert_true(m_fb.entry_points.length() == 1)
}

///|
test "wgpu prune_candidates respects TileConfig limits" {
  let small = @kernel.gemm_spec(
    "s",
    m=16,
    n=16,
    k=16,
    block_m=8,
    block_n=8,
    staged=true,
  )
  let huge = @kernel.gemm_spec(
    "h",
    m=64,
    n=64,
    k=64,
    block_m=32,
    block_n=32,
    staged=true,
  )
  let cfg = @kernel.TileConfig::new(
    max_workgroup_size=128,
    max_shared_bytes=4096,
  )
  let kept = @wgpu.prune_candidates([small, huge], cfg)
  assert_eq(kept.length(), 1)
  assert_eq(kept[0].name, "s")
}

///|
test "wgpu emit_naga validates all ops without string WGSL templates" {
  let swz = @kernel.synthesize_swizzle(rows=8, cols=8)
  let ops : Array[@kernel.KernelSpec] = [
    @kernel.elementwise_spec("ew", @kernel.ElemOp::Relu, 16),
    @kernel.gemm_spec("mm64", m=8, n=8, k=40, block_m=8, block_n=8, staged=true),
    @kernel.gemm_spec(
      "mm_swz",
      m=8,
      n=8,
      k=8,
      block_m=8,
      block_n=8,
      staged=true,
      swizzle?=swz,
    ),
    @kernel.rmsnorm_spec("rn", rows=2, cols=8),
    @kernel.softmax_spec("sm", rows=2, cols=8),
    @kernel.rope_spec("rp", seq_len=4, head_dim=8),
    @kernel.matmul_quant_spec("qmm", m=4, n=4, k=4, weight_dtype=@kernel.Int8),
    @kernel.flash_attn_spec("fa", seq_len=4, head_dim=4),
    @kernel.flash_attn3_spec(
      "fa3",
      seq_len=4,
      head_dim=4,
      causal=true,
      q_heads=2,
      kv_heads=1,
    ),
    @kernel.flash_attn3_spec(
      "fa3_paged",
      seq_len=4,
      head_dim=4,
      causal=true,
      q_heads=2,
      kv_heads=1,
      window=2,
      alibi_slope=0.125,
      page_size=2,
      paged_kv=true,
      fp8_scale=0.5,
    ),
    @kernel.assoc_scan_spec("sc", rows=2, cols=8),
    @kernel.assoc_scan_spec(
      "sc_aff",
      rows=2,
      cols=8,
      scan_op=@kernel.ScanOp::Affine,
    ),
    @kernel.chunk_ssm_spec("ssm", seq_len=8, state_dim=4, chunk_size=4),
    @kernel.TileProgram::new("tp", num_inputs=2, out_len=16, block=(4, 4))
    .add_ptr(
      0,
      @kernel.make_block_ptr(
        0,
        shape=(4, 4),
        strides=(4, 1),
        block_shape=(4, 4),
      ),
    )
    .add_ptr(
      1,
      @kernel.make_block_ptr(
        1,
        shape=(4, 4),
        strides=(4, 1),
        block_shape=(4, 4),
      ),
    )
    .add_ptr(
      2,
      @kernel.make_block_ptr(
        0,
        shape=(4, 4),
        strides=(4, 1),
        block_shape=(4, 4),
      ),
    )
    .tl_load(0, 0)
    .tl_load(1, 1)
    .tl_dot(2, 0, 1)
    .tl_elem(3, @kernel.ElemOp::Relu, 2)
    .tl_store(2, 3)
    .to_spec([16, 16]),
  ]
  for spec in ops {
    let wgsl = @wgpu.emit_wgsl(spec)
    assert_true(wgsl.contains("@compute"))
  }
  let fa3_wgsl = @wgpu.emit_wgsl(
    @kernel.flash_attn3_spec(
      "fa3_check",
      seq_len=4,
      head_dim=4,
      causal=true,
      q_heads=2,
      kv_heads=1,
      window=2,
      alibi_slope=0.125,
      page_size=2,
      paged_kv=true,
    ),
  )
  assert_true(fa3_wgsl.contains("buf_pt"))
  let ssm_wgsl = @wgpu.emit_wgsl(
    @kernel.chunk_ssm_spec("ssm_check", seq_len=8, state_dim=4, chunk_size=4),
  )
  assert_true(ssm_wgsl.contains("buf_bx"))
}
