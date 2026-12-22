// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "parse_tile_attr and kernel spec constructors" {
  let attr = @kernel.parse_tile_attr(
    "#tile.kernel(tier=\"staged\", block=[16, 16], stages=2)",
  )
  assert_eq(attr.tier, "staged")
  assert_eq(attr.block, [16, 16])
  assert_eq(attr.stages, 2)

  let spec = @kernel.gemm_spec("matmul", m=32, n=32, k=16, staged=true)
  assert_eq(spec.inputs.length(), 2)
  assert_eq(spec.outputs[0].len, 1024)
}

///|
test "quantized weight blocks, int4 pack/unpack, and fuse specs" {
  let w = [-3.0, -1.0, 0.0, 1.0, 3.0, 7.0, -8.0, 2.0]
  let packed = @kernel.pack_int4_tile(w[:])
  assert_eq(packed.length(), 4)
  assert_eq(@kernel.unpack_int4_tile(packed[:], 8), w)

  let weights = [1.5, -2.0, 0.25, 3.0, -0.5, 4.0, 2.0, -1.0]
  let (qw, sc) = @kernel.quantize_weight_blocks(
    weights[:],
    @kernel.Int8,
    group_size=4,
  )
  let dq = @kernel.dequantize_weight_blocks(qw[:], sc[:], group_size=4)
  for i in 0..<weights.length() {
    assert_true((dq[i] - weights[i]).abs() < 0.05)
  }

  let qmm = @kernel.matmul_quant_spec(
    "qmm",
    m=2,
    n=4,
    k=2,
    weight_dtype=@kernel.Int8,
    group_size=4,
  )
  assert_eq(qmm.inputs.length(), 3)
  assert_eq(qmm.outputs[0].len, 8)

  let arr = @arrange.Arrange::from_shape([2, 2]).pad(
    before=[0, 0],
    after=[1, 1],
    mode=Zero,
  )
  let r_spec = @kernel.reindex_spec("rx", arr, @kernel.Scale(2.0))
  assert_eq(r_spec.outputs[0].len, 9)
  let rr_spec = @kernel.reindex_reduce_spec(
    "rr",
    arr,
    rows=3,
    cols=3,
    @kernel.Relu,
    @kernel.Sum,
  )
  assert_eq(rr_spec.outputs[0].len, 3)

  let ext = @kernel.flash_attn_spec(
    "attn_gqa",
    seq_len=4,
    head_dim=2,
    causal=true,
    q_heads=2,
    kv_heads=1,
    window=2,
  )
  assert_eq(ext.inputs[0].len, 16)
  assert_eq(ext.inputs[1].len, 8)
}
