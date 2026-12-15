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
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) =>
      [(h + 2 * pad - kh) / stride + 1, (w + 2 * pad - kw) / stride + 1]
    Elementwise(_) => [flat_len]
  }
}

///|
/// Execute `spec` on the CPU backend directly over `moonvec.NDArray` buffers.
pub fn CpuBackend::execute_nd(
  self : CpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[@moonvec.NDArray],
) -> Array[@moonvec.NDArray] raise {
  let raw : Array[Array[Double]] = []
  for nd in inputs {
    raw.push(nd.to_doubles())
  }
  let outs = self.execute(spec, raw)
  let shape = cpu_nd_output_shape(spec, outs[0].length())
  outs.map(o => @moonvec.from_doubles(o, shape))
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
  }
}

///|
pub extend CpuBackend with @kernel.TileBackend::{name, execute}
