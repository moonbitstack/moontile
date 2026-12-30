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
fn cpu_rmsnorm(
  threads : Int32,
  rows : Int32,
  cols : Int32,
  eps : Double,
  inputs : Array[Array[Double]],
) -> Array[Double] raise {
  if rows <= 0 || cols <= 0 {
    return []
  }
  let x = inputs[0]
  let weight = inputs[1]
  let tile_bytes = cols * 8
  let out_buf = @slice.MutByteSlice::alloc(rows * tile_bytes)
  let knobs = @omp.Knobs::new(threads~)
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(rows),
      out_buf,
      tile_bytes~,
      (ctx, tile) => {
        let r = ctx.block_x
        let base = r * cols
        let mut sq = 0.0
        for c in 0..<cols {
          let v = x[base + c]
          sq = sq + v * v
        }
        let inv_rms = 1.0 / (sq / cols.to_double() + eps).sqrt()
        for c in 0..<cols {
          tile.put_f64(c * 8, x[base + c] * inv_rms * weight[c])
        }
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, rows * cols)
}

///|
fn cpu_conv2d(
  threads : Int32,
  h : Int32,
  w : Int32,
  kh : Int32,
  kw : Int32,
  stride : Int32,
  pad : Int32,
  inputs : Array[Array[Double]],
) -> Array[Double] raise {
  let out_h = (h + 2 * pad - kh) / stride + 1
  let out_w = (w + 2 * pad - kw) / stride + 1
  if out_h <= 0 || out_w <= 0 {
    return []
  }
  let input = inputs[0]
  let kern = inputs[1]
  let tile_bytes = out_w * 8
  let out_buf = @slice.MutByteSlice::alloc(out_h * tile_bytes)
  let knobs = @omp.Knobs::new(threads~)
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(out_h),
      out_buf,
      tile_bytes~,
      (ctx, tile) => {
        let oy = ctx.block_x
        for ox in 0..<out_w {
          let mut acc = 0.0
          for ky in 0..<kh {
            for kx in 0..<kw {
              let iy = oy * stride + ky - pad
              let ix = ox * stride + kx - pad
              if iy >= 0 && iy < h && ix >= 0 && ix < w {
                acc = acc + input[iy * w + ix] * kern[ky * kw + kx]
              }
            }
          }
          tile.put_f64(ox * 8, acc)
        }
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, out_h * out_w)
}

///|
fn cpu_rope(
  threads : Int32,
  seq_len : Int32,
  head_dim : Int32,
  theta : Double,
  inputs : Array[Array[Double]],
) -> Array[Double] raise {
  if seq_len <= 0 || head_dim <= 0 {
    return []
  }
  let x = inputs[0]
  let half = head_dim / 2
  let tile_bytes = head_dim * 8
  let out_buf = @slice.MutByteSlice::alloc(seq_len * tile_bytes)
  let knobs = @omp.Knobs::new(threads~)
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(seq_len),
      out_buf,
      tile_bytes~,
      (ctx, tile) => {
        let pos = ctx.block_x
        let base = pos * head_dim
        for k in 0..<half {
          let exponent = (2 * k).to_double() / head_dim.to_double()
          let inv_freq = 1.0 / @math.pow(theta, exponent)
          let angle = pos.to_double() * inv_freq
          let cos_a = @math.cos(angle)
          let sin_a = @math.sin(angle)
          let x0 = x[base + 2 * k]
          let x1 = x[base + 2 * k + 1]
          tile.put_f64(2 * k * 8, x0 * cos_a - x1 * sin_a)
          tile.put_f64((2 * k + 1) * 8, x0 * sin_a + x1 * cos_a)
        }
        if head_dim % 2 == 1 {
          tile.put_f64((head_dim - 1) * 8, x[base + head_dim - 1])
        }
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, seq_len * head_dim)
}

///|
fn cpu_softmax(
  threads : Int32,
  rows : Int32,
  cols : Int32,
  inputs : Array[Array[Double]],
) -> Array[Double] raise {
  if rows <= 0 || cols <= 0 {
    return []
  }
  let x = inputs[0]
  let tile_bytes = cols * 8
  let out_buf = @slice.MutByteSlice::alloc(rows * tile_bytes)
  let knobs = @omp.Knobs::new(threads~)
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(rows),
      out_buf,
      tile_bytes~,
      (ctx, tile) => {
        let r = ctx.block_x
        let base = r * cols
        let mut max_v = x[base]
        for c in 1..<cols {
          if x[base + c] > max_v {
            max_v = x[base + c]
          }
        }
        let exps = Array::make(cols, 0.0)
        let mut sum_e = 0.0
        for c in 0..<cols {
          let e = @math.exp(x[base + c] - max_v)
          exps[c] = e
          sum_e = sum_e + e
        }
        for c in 0..<cols {
          tile.put_f64(c * 8, exps[c] / sum_e)
        }
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, rows * cols)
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
