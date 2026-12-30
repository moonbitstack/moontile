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
/// Execute `spec` on the CPU backend directly over `moonvec.NDArray` buffers.
/// Contiguous `@moonvec.F32` `Gemm` runs directly over `@slice.MutByteSlice`
/// with zero `Array[Double]` or `Array[Float]` staging allocations.
pub fn CpuBackend::execute_nd(
  self : CpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[@moonvec.NDArray],
) -> Array[@moonvec.NDArray] raise {
  let is_f32 = !inputs.is_empty() && inputs[0].dtype() == @moonvec.F32
  if is_f32 {
    match spec.op {
      Gemm(m~, n~, k~) =>
        if inputs.length() == 2 &&
          inputs[0].is_contiguous() &&
          inputs[1].is_contiguous() &&
          inputs[1].dtype() == @moonvec.F32 {
          let a_slice = inputs[0].as_mut_byte_slice()
          let b_slice = inputs[1].as_mut_byte_slice()
          let c_slice = @slice.MutByteSlice::alloc(m * n * 4)
          gemm_f32_slices(self, a_slice, b_slice, c_slice, m, n, k)
          return [
            @moonvec.from_mut_byte_slice(c_slice, [m, n], dtype=@moonvec.F32),
          ]
        }
      _ => ()
    }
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
        @omp.dispatch_grid_par(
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
      [read_f64_array(out_buf, out_h * out_w)]
    }
    FlashAttn(seq_len~, head_dim~) =>
      [
        cpu_flash_attn3(
          self.threads,
          seq_len,
          head_dim,
          false,
          1,
          1,
          0,
          0.0,
          16,
          false,
          1.0,
          inputs,
        ),
      ]
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads~, kv_heads~, window~) =>
      [
        cpu_flash_attn3(
          self.threads,
          seq_len,
          head_dim,
          causal,
          q_heads,
          kv_heads,
          window,
          0.0,
          16,
          false,
          1.0,
          inputs,
        ),
      ]
    FlashAttn3(
      seq_len~,
      head_dim~,
      causal~,
      q_heads~,
      kv_heads~,
      window~,
      alibi_slope~,
      page_size~,
      paged_kv~,
      fp8_scale~,
    ) =>
      [
        cpu_flash_attn3(
          self.threads,
          seq_len,
          head_dim,
          causal,
          q_heads,
          kv_heads,
          window,
          alibi_slope,
          page_size,
          paged_kv,
          fp8_scale,
          inputs,
        ),
      ]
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
    MatMulQuant(m~, n~, k~, weight_dtype~, group_size~) =>
      [
        cpu_matmul_quant(
          self.threads,
          m,
          n,
          k,
          weight_dtype,
          group_size,
          inputs,
        ),
      ]
    Reindex(out_len~, index_map~, op~) =>
      [cpu_reindex(self.threads, out_len, index_map, op, inputs)]
    ReindexReduce(rows~, cols~, index_map~, op~, reduce~) =>
      [
        cpu_reindex_reduce(
          self.threads,
          rows,
          cols,
          index_map,
          op,
          reduce,
          inputs,
        ),
      ]
    AssocScan(rows~, cols~, scan_op~) =>
      [@kernel.eval_assoc_scan(rows, cols, scan_op, inputs)]
    ChunkSsm(seq_len~, state_dim~, chunk_size~) =>
      [
        @kernel.eval_chunk_ssm(
          seq_len,
          state_dim,
          chunk_size,
          inputs[0],
          inputs[1],
        ),
      ]
    Program(prog) => [cpu_exec_program(prog, inputs)]
  }
}

///|
pub extend CpuBackend with @kernel.TileBackend::{name, execute}
