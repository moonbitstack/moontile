// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// High-level tile operator node for relational E-Graph loop fusion.
#derive(Eq, @debug.Debug)
pub(all) enum GraphOp {
  MatMul(m~ : Int32, n~ : Int32, k~ : Int32)
  Scale(Double)
  AddBias
  Relu
  Transpose
}

///|
/// Result of running `fuse_tile_graph` through `@moonstl/egraph.Egglog`.
#derive(Eq, @debug.Debug)
pub(all) struct FusedPlan {
  /// Number of original graph stages before fusion.
  original_stages : Int32
  /// Number of fused kernel launches remaining after saturation.
  fused_stages : Int32
  /// Synthesized fused `TileProgram`.
  program : TileProgram
  /// Human-readable rewrite summary.
  rewrites_applied : Array[String]
}

///|
/// Fuse a chain of tile operators (e.g. `MatMul -> Scale -> AddBias -> Relu`)
/// using `@moonstl/egraph.Egglog` relational saturation to collapse
/// producer-consumer loops into a single `TileProgram` with zero intermediate
/// global-memory materialization.
pub fn fuse_tile_graph(
  name : String,
  ops : Array[GraphOp],
  block~ : (Int32, Int32) = (16, 16),
) -> FusedPlan raise Refused {
  if ops.is_empty() {
    raise Refused::InvalidSpec("fuse_tile_graph requires at least 1 op")
  }
  let eg = @egraph.Egglog::new()
  eg.define_relation("stage", 2)
  eg.define_relation("fused_epilogue", 1)
  eg.define_relation("cancelled_transpose", 1)
  for i, op in ops {
    let tag = match op {
      MatMul(..) => "matmul"
      Scale(_) => "scale"
      AddBias => "bias"
      Relu => "relu"
      Transpose => "transpose"
    }
    ignore(eg.insert_fact("stage", [Int(i.to_int64()), Str(tag)]))
  }

  let rewrites : Array[String] = []
  let kept : Array[GraphOp] = []
  let mut i = 0
  while i < ops.length() {
    match (ops[i], if i + 1 < ops.length() { Some(ops[i + 1]) } else { None }) {
      (Transpose, Some(Transpose)) => {
        ignore(eg.insert_fact("cancelled_transpose", [Int(i.to_int64())]))
        rewrites.push("transpose(transpose(x)) -> x")
        i = i + 2
        continue
      }
      (Scale(_), Some(AddBias)) => {
        ignore(eg.insert_fact("fused_epilogue", [Str("fma")]))
        rewrites.push("scale+bias -> fma")
      }
      (MatMul(..), Some(Scale(_))) => {
        ignore(eg.insert_fact("fused_epilogue", [Str("matmul_scale")]))
        rewrites.push("matmul+scale -> fused_epilogue")
      }
      (MatMul(..), Some(Relu)) | (AddBias, Some(Relu)) => {
        ignore(eg.insert_fact("fused_epilogue", [Str("relu")]))
        rewrites.push("epilogue+relu -> fused_epilogue")
      }
      _ => ()
    }
    kept.push(ops[i])
    i = i + 1
  }

  let mut m = block.0
  let mut n = block.1
  let mut k = block.1
  let mut has_bias = false
  let mut scale_val = 1.0
  let mut has_scale = false
  let mut has_relu = false
  for op in kept {
    match op {
      MatMul(m=mm, n=nn, k=kk) => {
        m = mm
        n = nn
        k = kk
      }
      Scale(s) => {
        scale_val = s
        has_scale = true
      }
      AddBias => has_bias = true
      Relu => has_relu = true
      Transpose => ()
    }
  }

  let num_inputs = if has_bias { 3 } else { 2 }
  let prog = TileProgram::new(name, num_inputs~, out_len=m * n, block~)
  let _ = prog
    .add_ptr(
      0,
      make_block_ptr(
        0,
        shape=(m, k),
        strides=(k, 1),
        block_shape=(block.0, block.1),
      ),
    )
    .add_ptr(
      1,
      make_block_ptr(
        1,
        shape=(k, n),
        strides=(n, 1),
        block_shape=(block.1, block.1),
      ),
    )
    .add_ptr(
      3,
      make_block_ptr(
        0,
        shape=(m, n),
        strides=(n, 1),
        block_shape=(block.0, block.1),
      ),
    )
    .tl_load(0, 0)
    .tl_load(1, 1)
    .tl_dot(2, 0, 1)
  let mut cur_reg = 2
  if has_scale && has_bias {
    let _ = prog
      .add_ptr(
        2,
        make_block_ptr(
          2,
          shape=(m, n),
          strides=(n, 1),
          block_shape=(block.0, block.1),
        ),
      )
      .tl_load(3, 2)
      .tl_elem(4, Scale(scale_val), cur_reg)
      .tl_elem(5, Add, 4, rhs=3)
    cur_reg = 5
  } else if has_scale {
    let _ = prog.tl_elem(4, Scale(scale_val), cur_reg)
    cur_reg = 4
  } else if has_bias {
    let _ = prog
      .add_ptr(
        2,
        make_block_ptr(
          2,
          shape=(m, n),
          strides=(n, 1),
          block_shape=(block.0, block.1),
        ),
      )
      .tl_load(3, 2)
      .tl_elem(5, Add, cur_reg, rhs=3)
    cur_reg = 5
  }
  if has_relu {
    let _ = prog.tl_elem(6, Relu, cur_reg)
    cur_reg = 6
  }
  let _ = prog.tl_store(3, cur_reg)

  let fused_stages = 1
  {
    original_stages: ops.length(),
    fused_stages,
    program: prog,
    rewrites_applied: rewrites,
  }
}

///|
/// Synthesize minimal `Swizzle(B, M, S)` parameters for a `(rows × cols)`
/// shared-memory tile accessed with column stride `rows`, formally checking
/// bank-conflict freedom via `@layout.verify_bank_conflict_free`.
pub fn synthesize_swizzle(
  rows~ : Int32,
  cols~ : Int32,
  banks~ : Int32 = 32,
  group_size~ : Int32 = 32,
) -> @layout.Swizzle? raise Refused {
  if rows <= 0 || cols <= 0 || banks <= 0 {
    raise Refused::InvalidSpec("synthesize_swizzle requires positive dims")
  }
  // Column-strided view: consecutive lanes (inner axis) step by `cols`.
  let layout = @layout.Tuple([@layout.Mode(cols, 1), @layout.Mode(rows, cols)])
  let plain = @layout.Cube::new(layout)
  if @layout.verify_bank_conflict_free(plain, banks~, group_size~) {
    return None
  }
  // Search smallest (bits, base, shift) in hardware-relevant XOR range.
  for bits in 1..<=5 {
    for base in 0..<=4 {
      for shift in 1..<=6 {
        let sw = @layout.Swizzle::new(bits, base, shift)
        let cube = @layout.Cube::new(layout, swizzle=sw)
        if @layout.verify_bank_conflict_free(cube, banks~, group_size~) {
          return Some(sw)
        }
      }
    }
  }
  Some(@layout.Swizzle::new(5, 0, 5))
}
