// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "tile_program dot + elem + store matches reference" {
  let a = [1.0, 2.0, 3.0, 4.0]
  let b = [5.0, 6.0, 7.0, 8.0]
  let prog = @kernel.TileProgram::new(
      "matmul2",
      num_inputs=2,
      out_len=4,
      block=(2, 2),
    )
    .add_ptr(
      0,
      @kernel.make_block_ptr(
        0,
        shape=(2, 2),
        strides=(2, 1),
        block_shape=(2, 2),
      ),
    )
    .add_ptr(
      1,
      @kernel.make_block_ptr(
        1,
        shape=(2, 2),
        strides=(2, 1),
        block_shape=(2, 2),
      ),
    )
    .add_ptr(
      2,
      @kernel.make_block_ptr(
        0,
        shape=(2, 2),
        strides=(2, 1),
        block_shape=(2, 2),
      ),
    )
    .tl_load(0, 0)
    .tl_load(1, 1)
    .tl_dot(2, 0, 1)
    .tl_elem(3, @kernel.ElemOp::Scale(2.0), 2)
    .tl_store(2, 3)
  let out = @kernel.eval_program(prog, [a, b])
  // [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]; *2 = [[38,44],[86,100]]
  assert_eq(out, [38.0, 44.0, 86.0, 100.0])
}

///|
test "egraph fuse_tile_graph collapses MatMul->Scale->Bias->Relu into 1 kernel" {
  let plan = @kernel.fuse_tile_graph(
    "fused_mlp",
    [
      @kernel.GraphOp::MatMul(m=2, n=2, k=2),
      @kernel.GraphOp::Scale(0.5),
      @kernel.GraphOp::AddBias,
      @kernel.GraphOp::Relu,
    ],
    block=(2, 2),
  )
  assert_eq(plan.original_stages, 4)
  assert_eq(plan.fused_stages, 1)
  assert_true(plan.rewrites_applied.length() >= 2)
  let a = [1.0, 2.0, 3.0, 4.0]
  let b = [1.0, 0.0, 0.0, 1.0]
  let bias = [-1.0, 0.0, 0.0, -10.0]
  let out = @kernel.eval_program(plan.program, [a, b, bias])
  // [[1,2],[3,4]] * 0.5 + [[-1,0],[0,-10]] = [[-0.5, 1.0], [1.5, -8.0]] -> relu
  assert_eq(out, [0.0, 1.0, 1.5, 0.0])
}

///|
test "synthesize_swizzle finds bank-conflict-free params" {
  let sw = @kernel.synthesize_swizzle(rows=32, cols=32, banks=32, group_size=32)
  assert_true(sw is Some(_))
  match sw {
    Some(s) => {
      let layout = @layout.Tuple([@layout.Mode(32, 1), @layout.Mode(32, 32)])
      let cube = @layout.Cube::new(layout, swizzle=s)
      assert_true(
        @layout.verify_bank_conflict_free(cube, banks=32, group_size=32),
      )
    }
    None => fail("expected swizzle")
  }
}

///|
test "assoc_scan and chunk_ssm match sequential recurrence" {
  let xs = [1.0, 2.0, 3.0, 4.0]
  assert_eq(@kernel.eval_assoc_scan(1, 4, @kernel.ScanOp::Add, [xs]), [
    1.0, 3.0, 6.0, 10.0,
  ])
  let a = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
  let bx = [2.0, 1.0, 3.0, 0.0, 1.0, 2.0]
  let chunked = @kernel.eval_chunk_ssm(6, 1, 2, a, bx)
  let seq = @kernel.eval_assoc_scan(1, 6, @kernel.ScanOp::Affine, [a, bx])
  for i in 0..<6 {
    assert_true((chunked[i] - seq[i]).abs() < 1.0e-12)
  }
}

///|
test "ocp mx block quantize dequantize and dot roundtrip" {
  let a = Array::make(32, 1.5F)
  let b = Array::make(32, 2.0F)
  let ma = @kernel.quantize_mx_block(a[:], format=@fp.MxFormat::MxFp8E4M3)
  let mb = @kernel.quantize_mx_block(b[:], format=@fp.MxFormat::MxFp8E4M3)
  let dot = @kernel.mx_dot_block(ma, mb)
  assert_true((dot - 96.0F).abs() < 1.0F)
  let da = @kernel.dequantize_mx_block(ma)
  assert_eq(da.length(), 32)
}

///|
test "tile_config moonknob merge precedence Preset < Config < Flat" {
  let cfg = @layout.TileConfig::new(max_stages=4, banks=16, subgroup_size=64)
  let resolved = @layout.TileConfig::resolve(config=cfg, banks=32)
  assert_eq(resolved.max_stages, 4)
  assert_eq(resolved.banks, 32)
  assert_eq(resolved.subgroup_size, 64)
}
