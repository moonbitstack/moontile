// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Deterministic CPU-hosted tile kernel simulator.
pub struct SimBackend {
  config : SimConfig
}

///|
/// Create a simulator backend.
pub fn SimBackend::new(
  config~ : SimConfig = SimConfig::default(),
) -> SimBackend {
  { config, }
}

///|
/// Execute `spec` deterministically and return `(outputs, trace)`.
pub fn SimBackend::run_traced(
  self : SimBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[Array[Double]],
) -> (Array[Array[Double]], SimTrace) raise @kernel.Refused {
  validate_inputs(spec, inputs)
  let swizzle_opt = match spec.tier {
    Raw(_) =>
      raise @kernel.Refused::UnsupportedOp(
        "SimBackend cannot interpret Raw WGSL tier directly",
      )
    Staged(swizzle~, ..) => swizzle
    Auto(_) => None
  }
  let staged = spec.tier is Staged(_)
  let mut workgroups_run : Int32 = 0
  let mut barriers_hit : Int32 = 0
  let mut subgroup_barriers : Int32 = 0
  let mut shared_reads : Int32 = 0
  let mut shared_writes : Int32 = 0
  let mut max_shared_used : Int32 = 0
  let mut bank_conflicts : Int32 = 0

  let outputs : Array[Array[Double]] = match spec.op {
    Elementwise(op) => {
      let n = spec.outputs[0].len
      let out = Array::make(n, 0.0)
      let a = inputs[0]
      let b = if inputs.length() > 1 { inputs[1] } else { a }
      let wg = if spec.workgroup.0 <= 0 { 64 } else { spec.workgroup.0 }
      let num_wgs = (n + wg - 1) / wg
      for w in 0..<num_wgs {
        workgroups_run = workgroups_run + 1
        let base = w * wg
        let active = if base + wg <= n { wg } else { n - base }
        if staged {
          let smem = SharedMem::new(wg, config=self.config)
          if wg > max_shared_used {
            max_shared_used = wg
          }
          for t in 0..<active {
            smem.write(t, t, eval_elem(op, a[base + t], b[base + t]))
          }
          smem.barrier(active, active)
          barriers_hit = barriers_hit + 1
          for t in 0..<active {
            out[base + t] = smem.read(t, t)
          }
          shared_reads = shared_reads + smem.reads
          shared_writes = shared_writes + smem.writes
          bank_conflicts = bank_conflicts + smem.bank_conflicts
        } else {
          for t in 0..<active {
            out[base + t] = eval_elem(op, a[base + t], b[base + t])
          }
        }
      }
      [out]
    }
    Gemm(m~, n~, k~) => {
      let (c, wgs, bh, sr, sw, ms, bc, sb) = sim_gemm(
        self.config,
        staged,
        swizzle_opt,
        spec.workgroup,
        m,
        n,
        k,
        inputs,
      )
      workgroups_run = workgroups_run + wgs
      barriers_hit = barriers_hit + bh
      shared_reads = shared_reads + sr
      shared_writes = shared_writes + sw
      if ms > max_shared_used {
        max_shared_used = ms
      }
      bank_conflicts = bank_conflicts + bc
      subgroup_barriers = subgroup_barriers + sb
      [c]
    }
    RmsNorm(rows~, cols~, eps~) => {
      let x = inputs[0]
      let weight = inputs[1]
      let out = Array::make(rows * cols, 0.0)
      for r in 0..<rows {
        workgroups_run = workgroups_run + 1
        let base = r * cols
        let mut sq = 0.0
        if staged {
          let smem = SharedMem::new(cols, config=self.config)
          if cols > max_shared_used {
            max_shared_used = cols
          }
          for c in 0..<cols {
            let v = x[base + c]
            smem.write(c, c, v * v)
          }
          smem.barrier(cols, cols)
          barriers_hit = barriers_hit + 1
          for c in 0..<cols {
            sq = sq + smem.read(0, c)
          }
          shared_reads = shared_reads + smem.reads
          shared_writes = shared_writes + smem.writes
        } else {
          for c in 0..<cols {
            let v = x[base + c]
            sq = sq + v * v
          }
        }
        let inv_rms = 1.0 / (sq / cols.to_double() + eps).sqrt()
        for c in 0..<cols {
          out[base + c] = x[base + c] * inv_rms * weight[c]
        }
      }
      [out]
    }
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) => {
      let input = inputs[0]
      let kern = inputs[1]
      let out_h = (h + 2 * pad - kh) / stride + 1
      let out_w = (w + 2 * pad - kw) / stride + 1
      let out = Array::make(out_h * out_w, 0.0)
      for oy in 0..<out_h {
        for ox in 0..<out_w {
          workgroups_run = workgroups_run + 1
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
          out[oy * out_w + ox] = acc
        }
      }
      [out]
    }
    FlashAttn(seq_len~, head_dim~) => {
      let (out, wgs) = sim_flash_attn3(
        seq_len, head_dim, false, 1, 1, 0, 0.0, 16, false, 1.0, inputs,
      )
      workgroups_run = workgroups_run + wgs
      [out]
    }
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads~, kv_heads~, window~) => {
      let (out, wgs) = sim_flash_attn3(
        seq_len, head_dim, causal, q_heads, kv_heads, window, 0.0, 16, false, 1.0,
        inputs,
      )
      workgroups_run = workgroups_run + wgs
      [out]
    }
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
    ) => {
      let (out, wgs) = sim_flash_attn3(
        seq_len, head_dim, causal, q_heads, kv_heads, window, alibi_slope, page_size,
        paged_kv, fp8_scale, inputs,
      )
      workgroups_run = workgroups_run + wgs
      [out]
    }
    Rope(seq_len~, head_dim~, theta~) => {
      let x = inputs[0]
      let out = Array::make(seq_len * head_dim, 0.0)
      let half = head_dim / 2
      for pos in 0..<seq_len {
        workgroups_run = workgroups_run + 1
        let base = pos * head_dim
        for k in 0..<half {
          let exponent = (2 * k).to_double() / head_dim.to_double()
          let inv_freq = 1.0 / @math.pow(theta, exponent)
          let angle = pos.to_double() * inv_freq
          let cos_a = @math.cos(angle)
          let sin_a = @math.sin(angle)
          let x0 = x[base + 2 * k]
          let x1 = x[base + 2 * k + 1]
          out[base + 2 * k] = x0 * cos_a - x1 * sin_a
          out[base + 2 * k + 1] = x0 * sin_a + x1 * cos_a
        }
        if head_dim % 2 == 1 {
          out[base + head_dim - 1] = x[base + head_dim - 1]
        }
      }
      [out]
    }
    Softmax(rows~, cols~) => {
      let x = inputs[0]
      let out = Array::make(rows * cols, 0.0)
      for r in 0..<rows {
        workgroups_run = workgroups_run + 1
        let base = r * cols
        let mut max_v = x[base]
        for c in 1..<cols {
          if x[base + c] > max_v {
            max_v = x[base + c]
          }
        }
        let mut sum_e = 0.0
        if staged {
          let smem = SharedMem::new(cols, config=self.config)
          if cols > max_shared_used {
            max_shared_used = cols
          }
          for c in 0..<cols {
            smem.write(c, c, @math.exp(x[base + c] - max_v))
          }
          smem.barrier(cols, cols)
          barriers_hit = barriers_hit + 1
          for c in 0..<cols {
            sum_e = sum_e + smem.read(0, c)
          }
          for c in 0..<cols {
            out[base + c] = smem.data[c] / sum_e
          }
          shared_reads = shared_reads + smem.reads
          shared_writes = shared_writes + smem.writes
        } else {
          for c in 0..<cols {
            let e = @math.exp(x[base + c] - max_v)
            out[base + c] = e
            sum_e = sum_e + e
          }
          for c in 0..<cols {
            out[base + c] = out[base + c] / sum_e
          }
        }
      }
      [out]
    }
    MatMulQuant(m~, n~, k~, weight_dtype~, group_size~) => {
      let a = inputs[0]
      let b_q = inputs[1]
      let scales = inputs[2]
      let gs = if group_size < 1 { 1 } else { group_size }
      let c = Array::make(m * n, 0.0)
      for i in 0..<m {
        workgroups_run = workgroups_run + 1
        for j in 0..<n {
          let mut sum = 0.0
          for kk in 0..<k {
            let b_idx = kk * n + j
            let g = b_idx / gs
            let sc = if g < scales.length() { scales[g] } else { 1.0 }
            let w = @kernel.quantize_scalar(b_q[b_idx], weight_dtype) * sc
            sum = sum + a[i * k + kk] * w
          }
          c[i * n + j] = sum
        }
      }
      [c]
    }
    Reindex(out_len~, index_map~, op~) => {
      let src = inputs[0]
      let rhs = if inputs.length() > 1 { inputs[1] } else { src }
      let out = Array::make(out_len, 0.0)
      workgroups_run = 1
      for idx in 0..<out_len {
        let src_idx = index_map[idx]
        let av = if src_idx >= 0 && src_idx < src.length() {
          src[src_idx]
        } else {
          0.0
        }
        let bv = if inputs.length() > 1 { rhs[idx] } else { av }
        out[idx] = eval_elem(op, av, bv)
      }
      [out]
    }
    ReindexReduce(rows~, cols~, index_map~, op~, reduce~) => {
      let src = inputs[0]
      let rhs = if inputs.length() > 1 { inputs[1] } else { src }
      let out = Array::make(rows, 0.0)
      for r in 0..<rows {
        workgroups_run = workgroups_run + 1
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
        out[r] = acc
      }
      [out]
    }
    AssocScan(rows~, cols~, scan_op~) => {
      workgroups_run = rows
      [@kernel.eval_assoc_scan(rows, cols, scan_op, inputs)]
    }
    ChunkSsm(seq_len~, state_dim~, chunk_size~) => {
      workgroups_run = state_dim
      [
        @kernel.eval_chunk_ssm(
          seq_len,
          state_dim,
          chunk_size,
          inputs[0],
          inputs[1],
        ),
      ]
    }
    Program(prog) => {
      workgroups_run = 1
      [@kernel.eval_program(prog, inputs)]
    }
  }

  (
    outputs,
    {
      workgroups_run,
      barriers_hit,
      subgroup_barriers,
      shared_reads,
      shared_writes,
      max_shared_used,
      bank_conflicts,
    },
  )
}

///|
pub impl @kernel.TileBackend for SimBackend with fn name(_self) {
  "sim"
}

///|
pub impl @kernel.TileBackend for SimBackend with fn execute(self, spec, inputs) {
  let (outputs, _) = self.run_traced(spec, inputs)
  outputs
}

///|
pub extend SimBackend with @kernel.TileBackend::{name, execute}

///|
/// Execute `spec` directly over `moonvec.NDArray` buffers and wrap each output
/// as an `NDArray` with its logical tensor shape.
pub fn SimBackend::execute_nd(
  self : SimBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[@moonvec.NDArray],
) -> Array[@moonvec.NDArray] raise {
  let raw : Array[Array[Double]] = []
  for nd in inputs {
    raw.push(nd.to_doubles())
  }
  let outs = self.execute(spec, raw)
  let shape = nd_output_shape(spec, outs[0].length())
  outs.map(o => @moonvec.from_doubles(o, shape))
}
