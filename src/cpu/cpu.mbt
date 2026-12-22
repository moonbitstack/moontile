// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Cache-tiled CPU execution backend backed by `@moondask/omp.dispatch_grid`.
pub struct CpuBackend {
  threads : Int32
}

///|
/// Create a CPU tile backend with the requested worker thread count.
pub fn CpuBackend::new(threads~ : Int32 = 4) -> CpuBackend {
  let t = if threads <= 0 { 1 } else { threads }
  { threads: t, }
}

///|
fn cpu_nd_output_shape(
  spec : @kernel.KernelSpec,
  flat_len : Int32,
) -> Array[Int32] {
  match spec.op {
    Gemm(m~, n~, ..) => [m, n]
    RmsNorm(rows~, cols~, ..) => [rows, cols]
    FlashAttn(seq_len~, head_dim~) => [seq_len, head_dim]
    FlashAttnEx(seq_len~, head_dim~, q_heads~, ..) =>
      [q_heads, seq_len, head_dim]
    Rope(seq_len~, head_dim~, ..) => [seq_len, head_dim]
    Softmax(rows~, cols~) => [rows, cols]
    MatMulQuant(m~, n~, ..) => [m, n]
    Reindex(out_len~, ..) => [out_len]
    ReindexReduce(rows~, ..) => [rows]
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) =>
      [(h + 2 * pad - kh) / stride + 1, (w + 2 * pad - kw) / stride + 1]
    Elementwise(_) => [flat_len]
  }
}

///|
/// Execute `spec` on the CPU backend directly over `moonvec.NDArray` buffers.
/// Preserves `@moonvec.F32` inputs through the dedicated `execute_f32` fast path.
pub fn CpuBackend::execute_nd(
  self : CpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[@moonvec.NDArray],
) -> Array[@moonvec.NDArray] raise {
  let is_f32 = !inputs.is_empty() && inputs[0].dtype() == @moonvec.F32
  if is_f32 {
    let f_in : Array[Array[Float]] = []
    for nd in inputs {
      f_in.push(nd.to_doubles().map(fn(v) { Float::from_double(v) }))
    }
    let f_out = self.execute_f32(spec, f_in)
    let shape = cpu_nd_output_shape(spec, f_out[0].length())
    return f_out.map(o => {
      @moonvec.from_doubles(
        o.map(fn(v) { v.to_double() }),
        shape,
        dtype=@moonvec.F32,
      )
    })
  }
  let raw : Array[Array[Double]] = []
  for nd in inputs {
    raw.push(nd.to_doubles())
  }
  let outs = self.execute(spec, raw)
  let shape = cpu_nd_output_shape(spec, outs[0].length())
  outs.map(o => @moonvec.from_doubles(o, shape))
}

///|
/// Tight 4-wide unrolled `Float` micro-kernel execution path avoiding `Double`
/// widening inside inner GEMM/Elementwise loops.
pub fn CpuBackend::execute_f32(
  self : CpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[Array[Float]],
) -> Array[Array[Float]] raise {
  match spec.op {
    Gemm(m~, n~, k~) => {
      if m <= 0 || n <= 0 {
        return [[]]
      }
      let a = inputs[0]
      let b = inputs[1]
      let out = Array::make(m * n, 0.0F)
      let knobs = @omp.Knobs::new(threads=self.threads)
      let tile_bytes = n * 4
      let out_buf = @slice.MutByteSlice::alloc(m * tile_bytes)
      ignore(
        @omp.dispatch_grid_par(
          @omp.Grid3::new(m),
          out_buf,
          tile_bytes~,
          (ctx, tile) => {
            let r = ctx.block_x
            let acc = Array::make(n, 0.0F)
            for kk in 0..<k {
              let av = a[r * k + kk]
              let b_row = kk * n
              let mut c = 0
              while c + 4 <= n {
                acc[c] = acc[c] + av * b[b_row + c]
                acc[c + 1] = acc[c + 1] + av * b[b_row + c + 1]
                acc[c + 2] = acc[c + 2] + av * b[b_row + c + 2]
                acc[c + 3] = acc[c + 3] + av * b[b_row + c + 3]
                c = c + 4
              }
              while c < n {
                acc[c] = acc[c] + av * b[b_row + c]
                c = c + 1
              }
            }
            for c in 0..<n {
              tile.put_f32(c * 4, acc[c])
            }
          },
          knobs~,
        ),
      )
      for i in 0..<(m * n) {
        out[i] = out_buf.get_f32(i * 4)
      }
      [out]
    }
    _ => {
      let d_in = inputs.map(arr => arr.map(fn(v) { v.to_double() }))
      let d_out = self.execute(spec, d_in)
      d_out.map(arr => arr.map(fn(v) { Float::from_double(v) }))
    }
  }
}

///|
/// Execute `spec` with `Bf16` quantized rounding across inputs and outputs.
pub fn CpuBackend::execute_bf16(
  self : CpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[Array[Double]],
) -> Array[Array[Double]] raise {
  let q_in = inputs.map(arr => @kernel.quantize_tile(arr[:], @kernel.Bf16))
  let outs = self.execute(spec, q_in)
  outs.map(arr => @kernel.quantize_tile(arr[:], @kernel.Bf16))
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

///|
pub impl @kernel.TileBackend for CpuBackend with fn name(_self) {
  "cpu"
}

///|
pub impl @kernel.TileBackend for CpuBackend with fn execute(self, spec, inputs) {
  validate_inputs(spec, inputs)
  match spec.tier {
    Raw(_) =>
      raise @kernel.Refused::UnsupportedOp(
        "CpuBackend cannot execute Raw WGSL tier",
      )
    _ => ()
  }
  let knobs = @omp.Knobs::new(threads=self.threads)
  match spec.op {
    Elementwise(op) => {
      let n = spec.outputs[0].len
      if n <= 0 {
        return [[]]
      }
      let tile_elems = if spec.workgroup.0 <= 0 { 64 } else { spec.workgroup.0 }
      let tiles = (n + tile_elems - 1) / tile_elems
      let out_buf = @slice.MutByteSlice::alloc(tiles * tile_elems * 8)
      let a = inputs[0]
      let b = if inputs.length() > 1 { inputs[1] } else { a }
      ignore(
        @omp.dispatch_grid(
          @omp.Grid3::new(tiles),
          out_buf,
          tile_bytes=tile_elems * 8,
          (ctx, tile) => {
            let base = ctx.block_x * tile_elems
            for i in 0..<tile_elems {
              let idx = base + i
              if idx < n {
                tile.put_f64(i * 8, eval_elem(op, a[idx], b[idx]))
              }
            }
          },
          knobs~,
        ),
      )
      [read_f64_array(out_buf, n)]
    }
    Gemm(m~, n~, k~) => {
      if m <= 0 || n <= 0 {
        return [[]]
      }
      let a = inputs[0]
      let b = inputs[1]
      let tile_bytes = n * 8
      let out_buf = @slice.MutByteSlice::alloc(m * tile_bytes)
      let bk = 16
      ignore(
        @omp.dispatch_grid(
          @omp.Grid3::new(m),
          out_buf,
          tile_bytes~,
          (ctx, tile) => {
            let r = ctx.block_x
            let acc = Array::make(n, 0.0)
            let mut k0 = 0
            while k0 < k {
              let k1 = if k0 + bk <= k { k0 + bk } else { k }
              for kk in k0..<k1 {
                let av = a[r * k + kk]
                for c in 0..<n {
                  acc[c] = acc[c] + av * b[kk * n + c]
                }
              }
              k0 = k0 + bk
            }
            for c in 0..<n {
              tile.put_f64(c * 8, acc[c])
            }
          },
          knobs~,
        ),
      )
      [read_f64_array(out_buf, m * n)]
    }
    RmsNorm(rows~, cols~, eps~) => {
      if rows <= 0 || cols <= 0 {
        return [[]]
      }
      let x = inputs[0]
      let weight = inputs[1]
      let tile_bytes = cols * 8
      let out_buf = @slice.MutByteSlice::alloc(rows * tile_bytes)
      ignore(
        @omp.dispatch_grid(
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
      [read_f64_array(out_buf, rows * cols)]
    }
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) => {
      let out_h = (h + 2 * pad - kh) / stride + 1
      let out_w = (w + 2 * pad - kw) / stride + 1
      if out_h <= 0 || out_w <= 0 {
        return [[]]
      }
      let input = inputs[0]
      let kern = inputs[1]
      let tile_bytes = out_w * 8
      let out_buf = @slice.MutByteSlice::alloc(out_h * tile_bytes)
      ignore(
        @omp.dispatch_grid(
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
      [read_f64_array(out_buf, out_h * out_w)]
    }
    FlashAttn(seq_len~, head_dim~) => {
      if seq_len <= 0 || head_dim <= 0 {
        return [[]]
      }
      let q = inputs[0]
      let k_mat = inputs[1]
      let v = inputs[2]
      let tile_bytes = head_dim * 8
      let out_buf = @slice.MutByteSlice::alloc(seq_len * tile_bytes)
      let scale = 1.0 / head_dim.to_double().sqrt()
      ignore(
        @omp.dispatch_grid(
          @omp.Grid3::new(seq_len),
          out_buf,
          tile_bytes~,
          (ctx, tile) => {
            let i = ctx.block_x
            let scores = Array::make(seq_len, 0.0)
            let mut max_s = -1.0e30
            for j in 0..<seq_len {
              let mut dot = 0.0
              for d in 0..<head_dim {
                dot = dot + q[i * head_dim + d] * k_mat[j * head_dim + d]
              }
              let s = dot * scale
              scores[j] = s
              if s > max_s {
                max_s = s
              }
            }
            let mut sum_exp = 0.0
            for j in 0..<seq_len {
              let e = @math.exp(scores[j] - max_s)
              scores[j] = e
              sum_exp = sum_exp + e
            }
            for d in 0..<head_dim {
              let mut acc = 0.0
              for j in 0..<seq_len {
                acc = acc + scores[j] / sum_exp * v[j * head_dim + d]
              }
              tile.put_f64(d * 8, acc)
            }
          },
          knobs~,
        ),
      )
      [read_f64_array(out_buf, seq_len * head_dim)]
    }
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads~, kv_heads~, window~) => {
      if q_heads <= 0 || seq_len <= 0 || head_dim <= 0 {
        return [[]]
      }
      let q = inputs[0]
      let k_mat = inputs[1]
      let v = inputs[2]
      let q_stride = seq_len * head_dim
      let total_rows = q_heads * seq_len
      let tile_bytes = head_dim * 8
      let out_buf = @slice.MutByteSlice::alloc(total_rows * tile_bytes)
      let scale = 1.0 / head_dim.to_double().sqrt()
      ignore(
        @omp.dispatch_grid_par(
          @omp.Grid3::new(total_rows),
          out_buf,
          tile_bytes~,
          (ctx, tile) => {
            let row = ctx.block_x
            let h = row / seq_len
            let i = row % seq_len
            let kv_h = h * kv_heads / q_heads
            let q_base = h * q_stride
            let kv_base = kv_h * q_stride
            let scores = Array::make(seq_len, -1.0e30)
            let mut max_s = -1.0e30
            for j in 0..<seq_len {
              let masked_causal = causal && j > i
              let dist = if i >= j { i - j } else { j - i }
              let masked_window = window > 0 && dist >= window
              if masked_causal || masked_window {
                continue
              }
              let mut dot = 0.0
              for d in 0..<head_dim {
                dot = dot +
                  q[q_base + i * head_dim + d] *
                  k_mat[kv_base + j * head_dim + d]
              }
              let s = dot * scale
              scores[j] = s
              if s > max_s {
                max_s = s
              }
            }
            let mut sum_exp = 0.0
            for j in 0..<seq_len {
              if scores[j] > -1.0e29 {
                let e = @math.exp(scores[j] - max_s)
                scores[j] = e
                sum_exp = sum_exp + e
              } else {
                scores[j] = 0.0
              }
            }
            let denom = if sum_exp == 0.0 { 1.0 } else { sum_exp }
            for d in 0..<head_dim {
              let mut acc = 0.0
              for j in 0..<seq_len {
                acc = acc + scores[j] / denom * v[kv_base + j * head_dim + d]
              }
              tile.put_f64(d * 8, acc)
            }
          },
          knobs~,
        ),
      )
      [read_f64_array(out_buf, q_heads * seq_len * head_dim)]
    }
    Rope(seq_len~, head_dim~, theta~) => {
      if seq_len <= 0 || head_dim <= 0 {
        return [[]]
      }
      let x = inputs[0]
      let half = head_dim / 2
      let tile_bytes = head_dim * 8
      let out_buf = @slice.MutByteSlice::alloc(seq_len * tile_bytes)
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
      [read_f64_array(out_buf, seq_len * head_dim)]
    }
    Softmax(rows~, cols~) => {
      if rows <= 0 || cols <= 0 {
        return [[]]
      }
      let x = inputs[0]
      let tile_bytes = cols * 8
      let out_buf = @slice.MutByteSlice::alloc(rows * tile_bytes)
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
      [read_f64_array(out_buf, rows * cols)]
    }
    MatMulQuant(m~, n~, k~, weight_dtype~, group_size~) => {
      if m <= 0 || n <= 0 {
        return [[]]
      }
      let a = inputs[0]
      let b_q = inputs[1]
      let scales = inputs[2]
      let gs = if group_size < 1 { 1 } else { group_size }
      let tile_bytes = n * 8
      let out_buf = @slice.MutByteSlice::alloc(m * tile_bytes)
      ignore(
        @omp.dispatch_grid_par(
          @omp.Grid3::new(m),
          out_buf,
          tile_bytes~,
          (ctx, tile) => {
            let r = ctx.block_x
            let acc = Array::make(n, 0.0)
            for kk in 0..<k {
              let av = a[r * k + kk]
              for c in 0..<n {
                let b_idx = kk * n + c
                let g = b_idx / gs
                let sc = if g < scales.length() { scales[g] } else { 1.0 }
                let w = @kernel.quantize_scalar(b_q[b_idx], weight_dtype) * sc
                acc[c] = acc[c] + av * w
              }
            }
            for c in 0..<n {
              tile.put_f64(c * 8, acc[c])
            }
          },
          knobs~,
        ),
      )
      [read_f64_array(out_buf, m * n)]
    }
    Reindex(out_len~, index_map~, op~) => {
      if out_len <= 0 {
        return [[]]
      }
      let src = inputs[0]
      let rhs = if inputs.length() > 1 { inputs[1] } else { src }
      let out_buf = @slice.MutByteSlice::alloc(out_len * 8)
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
      [read_f64_array(out_buf, out_len)]
    }
    ReindexReduce(rows~, cols~, index_map~, op~, reduce~) => {
      if rows <= 0 {
        return [[]]
      }
      let src = inputs[0]
      let rhs = if inputs.length() > 1 { inputs[1] } else { src }
      let out_buf = @slice.MutByteSlice::alloc(rows * 8)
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
      [read_f64_array(out_buf, rows)]
    }
  }
}

///|
pub extend CpuBackend with @kernel.TileBackend::{name, execute}
