// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn cpu_nd_output_shape(
  spec : @kernel.KernelSpec,
  flat_len : Int32,
) -> Array[Int32] {
  match spec.op {
    Gemm(m~, n~, ..) | MatMulQuant(m~, n~, ..) => [m, n]
    RmsNorm(rows~, cols~, ..)
    | Softmax(rows~, cols~)
    | AssocScan(rows~, cols~, ..) => [rows, cols]
    FlashAttn(seq_len~, head_dim~) | Rope(seq_len~, head_dim~, ..) =>
      [seq_len, head_dim]
    FlashAttnEx(seq_len~, head_dim~, q_heads~, ..)
    | FlashAttn3(seq_len~, head_dim~, q_heads~, ..) =>
      [q_heads, seq_len, head_dim]
    ChunkSsm(seq_len~, state_dim~, ..) => [seq_len, state_dim]
    Reindex(out_len~, ..) => [out_len]
    ReindexReduce(rows~, ..) => [rows]
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) =>
      [(h + 2 * pad - kh) / stride + 1, (w + 2 * pad - kw) / stride + 1]
    Elementwise(_) | Program(_) => [flat_len]
  }
}

///|
fn eval_elem(op : @kernel.ElemOp, a : Double, b : Double) -> Double {
  match op {
    Add => a + b
    Sub => a - b
    Mul => a * b
    Div => if b == 0.0 { 0.0 } else { a / b }
    Relu => if a > 0.0 { a } else { 0.0 }
    Scale(s) => a * s
    Fma(s, bias) => a * s + bias
  }
}

///|
fn validate_inputs(
  spec : @kernel.KernelSpec,
  inputs : Array[Array[Double]],
) -> Unit raise @kernel.Refused {
  if inputs.length() != spec.inputs.length() {
    raise @kernel.Refused::InvalidSpec(
      "expected \{spec.inputs.length()} inputs, got \{inputs.length()}",
    )
  }
  for i, desc in spec.inputs {
    if inputs[i].length() < desc.len {
      raise @kernel.Refused::OutOfBounds(
        "input '\{desc.name}' len \{inputs[i].length()} < \{desc.len}",
      )
    }
  }
}

///|
fn cpu_reindex(
  threads : Int32,
  out_len : Int32,
  index_map : Array[Int32],
  op : @kernel.ElemOp,
  inputs : Array[Array[Double]],
) -> Array[Double] raise {
  if out_len <= 0 {
    return []
  }
  let src = inputs[0]
  let rhs = if inputs.length() > 1 { inputs[1] } else { src }
  let out_buf = @slice.MutByteSlice::alloc(out_len * 8)
  let knobs = @omp.Knobs::new(threads~)
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(out_len),
      out_buf,
      tile_bytes=8,
      (ctx, tile) => {
        let idx = ctx.block_x
        let src_idx = index_map[idx]
        let av = if src_idx >= 0 && src_idx < src.length() {
          src[src_idx]
        } else {
          0.0
        }
        let bv = if inputs.length() > 1 { rhs[idx] } else { av }
        tile.put_f64(0, eval_elem(op, av, bv))
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, out_len)
}

///|
fn cpu_reindex_reduce(
  threads : Int32,
  rows : Int32,
  cols : Int32,
  index_map : Array[Int32],
  op : @kernel.ElemOp,
  reduce : @kernel.ReduceKind,
  inputs : Array[Array[Double]],
) -> Array[Double] raise {
  if rows <= 0 {
    return []
  }
  let src = inputs[0]
  let rhs = if inputs.length() > 1 { inputs[1] } else { src }
  let out_buf = @slice.MutByteSlice::alloc(rows * 8)
  let knobs = @omp.Knobs::new(threads~)
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(rows),
      out_buf,
      tile_bytes=8,
      (ctx, tile) => {
        let r = ctx.block_x
        let base = r * cols
        let mut acc = match reduce {
          Sum => 0.0
          Max => -1.0e30
          Min => 1.0e30
        }
        for c in 0..<cols {
          let idx = base + c
          let src_idx = index_map[idx]
          let av = if src_idx >= 0 && src_idx < src.length() {
            src[src_idx]
          } else {
            0.0
          }
          let bv = if inputs.length() > 1 { rhs[idx] } else { av }
          let val = eval_elem(op, av, bv)
          acc = match reduce {
            Sum => acc + val
            Max => if val > acc { val } else { acc }
            Min => if val < acc { val } else { acc }
          }
        }
        tile.put_f64(0, acc)
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, rows)
}

///|
fn read_f64_array(
  buf : @slice.MutByteSlice,
  count : Int32,
) -> Array[Double] raise {
  let out = Array::make(count, 0.0)
  for i in 0..<count {
    out[i] = buf.get_f64(i * 8)
  }
  out
}
