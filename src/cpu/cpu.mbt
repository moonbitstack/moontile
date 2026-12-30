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
/// Contiguous `@moonvec.F32` `Gemm` and `Elementwise` run directly over
/// `@slice.MutByteSlice` with zero `Array[Double]` or `Array[Float]` copies.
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
      Elementwise(op) => {
        let len = spec.outputs[0].len
        let ok_b = inputs.length() < 2 ||
          (inputs[1].is_contiguous() && inputs[1].dtype() == @moonvec.F32)
        if inputs[0].is_contiguous() && ok_b && len >= 0 {
          let a_slice = inputs[0].as_mut_byte_slice()
          let b_slice = if inputs.length() > 1 {
            inputs[1].as_mut_byte_slice()
          } else {
            a_slice
          }
          let out_slice = @slice.MutByteSlice::alloc(len * 4)
          elem_f32_slices(self, op, a_slice, b_slice, out_slice, len)
          return [
            @moonvec.from_mut_byte_slice(out_slice, [len], dtype=@moonvec.F32),
          ]
        }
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
    RmsNorm(rows~, cols~, eps~) =>
      [cpu_rmsnorm(self.threads, rows, cols, eps, inputs)]
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) =>
      [cpu_conv2d(self.threads, h, w, kh, kw, stride, pad, inputs)]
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
    Rope(seq_len~, head_dim~, theta~) =>
      [cpu_rope(self.threads, seq_len, head_dim, theta, inputs)]
    Softmax(rows~, cols~) => [cpu_softmax(self.threads, rows, cols, inputs)]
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
