// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for deterministic tile simulation and hazard checking.
#derive(Eq, @debug.Debug)
pub(all) struct SimConfig {
  check_races : Bool
  check_bounds : Bool
}

///|
/// Default simulator configuration with bounds and data-race checking enabled.
pub fn SimConfig::default() -> SimConfig {
  { check_races: true, check_bounds: true, }
}

///|
/// Execution trace produced by `SimBackend::run_traced`.
#derive(Eq, @debug.Debug)
pub(all) struct SimTrace {
  workgroups_run : Int32
  barriers_hit : Int32
  shared_reads : Int32
  shared_writes : Int32
  max_shared_used : Int32
}

///|
/// Simulated shared-memory region with epoch-based race and bounds detection.
pub struct SharedMem {
  data : Array[Double]
  priv write_epoch : Array[Int32]
  priv read_epoch : Array[Int32]
  priv writer_tid : Array[Int32]
  priv reader_tid : Array[Int32]
  priv mut epoch : Int32
  mut reads : Int32
  mut writes : Int32
  config : SimConfig
}

///|
/// Allocate a zero-initialized simulated shared-memory buffer.
pub fn SharedMem::new(
  len : Int32,
  config~ : SimConfig = SimConfig::default(),
) -> SharedMem {
  let n = if len < 0 { 0 } else { len }
  {
    data: Array::make(n, 0.0),
    write_epoch: Array::make(n, -1),
    read_epoch: Array::make(n, -1),
    writer_tid: Array::make(n, -1),
    reader_tid: Array::make(n, -1),
    epoch: 0,
    reads: 0,
    writes: 0,
    config,
  }
}

///|
/// Read a shared-memory slot for `tid`, checking bounds and write-read races.
pub fn SharedMem::read(
  self : SharedMem,
  tid : Int32,
  idx : Int32,
) -> Double raise @kernel.Refused {
  if idx < 0 || idx >= self.data.length() {
    if self.config.check_bounds {
      raise @kernel.Refused::OutOfBounds(
        "shared read at \{idx} outside [0, \{self.data.length()})",
      )
    }
    return 0.0
  }
  if self.config.check_races &&
    self.write_epoch[idx] == self.epoch &&
    self.writer_tid[idx] != tid {
    raise @kernel.Refused::RaceDetected(
      "read-write race at shared[\{idx}] between tid \{self.writer_tid[idx]} and \{tid}",
    )
  }
  self.read_epoch[idx] = self.epoch
  self.reader_tid[idx] = tid
  self.reads = self.reads + 1
  self.data[idx]
}

///|
/// Write a shared-memory slot for `tid`, checking bounds and write-write/read-write races.
pub fn SharedMem::write(
  self : SharedMem,
  tid : Int32,
  idx : Int32,
  val : Double,
) -> Unit raise @kernel.Refused {
  if idx < 0 || idx >= self.data.length() {
    if self.config.check_bounds {
      raise @kernel.Refused::OutOfBounds(
        "shared write at \{idx} outside [0, \{self.data.length()})",
      )
    }
    return
  }
  if self.config.check_races {
    if self.write_epoch[idx] == self.epoch && self.writer_tid[idx] != tid {
      raise @kernel.Refused::RaceDetected(
        "write-write race at shared[\{idx}] between tid \{self.writer_tid[idx]} and \{tid}",
      )
    }
    if self.read_epoch[idx] == self.epoch && self.reader_tid[idx] != tid {
      raise @kernel.Refused::RaceDetected(
        "write-after-read race at shared[\{idx}] between tid \{self.reader_tid[idx]} and \{tid}",
      )
    }
  }
  self.write_epoch[idx] = self.epoch
  self.writer_tid[idx] = tid
  self.writes = self.writes + 1
  self.data[idx] = val
}

///|
/// Advance the workgroup barrier epoch, enforcing uniform thread participation.
pub fn SharedMem::barrier(
  self : SharedMem,
  arrived_threads : Int32,
  expected_threads : Int32,
) -> Unit raise @kernel.Refused {
  if arrived_threads != expected_threads {
    raise @kernel.Refused::BarrierDeadlock(
      "barrier deadlock: \{arrived_threads}/\{expected_threads} threads arrived",
    )
  }
  self.epoch = self.epoch + 1
}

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
/// Execute `spec` deterministically and return `(outputs, trace)`.
pub fn SimBackend::run_traced(
  self : SimBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[Array[Double]],
) -> (Array[Array[Double]], SimTrace) raise @kernel.Refused {
  validate_inputs(spec, inputs)
  match spec.tier {
    Raw(_) =>
      raise @kernel.Refused::UnsupportedOp(
        "SimBackend cannot interpret Raw WGSL tier directly",
      )
    _ => ()
  }
  let staged = spec.tier is Staged(_)
  let mut workgroups_run : Int32 = 0
  let mut barriers_hit : Int32 = 0
  let mut shared_reads : Int32 = 0
  let mut shared_writes : Int32 = 0
  let mut max_shared_used : Int32 = 0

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
        } else {
          for t in 0..<active {
            out[base + t] = eval_elem(op, a[base + t], b[base + t])
          }
        }
      }
      [out]
    }
    Gemm(m~, n~, k~) => {
      let a = inputs[0]
      let b = inputs[1]
      let c = Array::make(m * n, 0.0)
      let bm = if spec.workgroup.0 <= 0 { 16 } else { spec.workgroup.0 }
      let bn = if spec.workgroup.1 <= 0 { 16 } else { spec.workgroup.1 }
      let bk = 16
      let wg_m = (m + bm - 1) / bm
      let wg_n = (n + bn - 1) / bn
      for wm in 0..<wg_m {
        for wn in 0..<wg_n {
          workgroups_run = workgroups_run + 1
          let r0 = wm * bm
          let c0 = wn * bn
          let rm = if r0 + bm <= m { bm } else { m - r0 }
          let rn = if c0 + bn <= n { bn } else { n - c0 }
          let acc = Array::make(rm * rn, 0.0)
          if staged {
            let smem_len = bm * bk + bk * bn
            if smem_len > max_shared_used {
              max_shared_used = smem_len
            }
            let smem = SharedMem::new(smem_len, config=self.config)
            let b_off = bm * bk
            let mut k0 = 0
            while k0 < k {
              let rk = if k0 + bk <= k { bk } else { k - k0 }
              for i in 0..<rm {
                for kk in 0..<rk {
                  smem.write(i * bn, i * bk + kk, a[(r0 + i) * k + k0 + kk])
                }
              }
              for kk in 0..<rk {
                for j in 0..<rn {
                  smem.write(j, b_off + kk * bn + j, b[(k0 + kk) * n + c0 + j])
                }
              }
              smem.barrier(rm * rn, rm * rn)
              barriers_hit = barriers_hit + 1
              for i in 0..<rm {
                for j in 0..<rn {
                  let mut sum = acc[i * rn + j]
                  let tid = i * rn + j
                  for kk in 0..<rk {
                    sum = sum +
                      smem.read(tid, i * bk + kk) *
                      smem.read(tid, b_off + kk * bn + j)
                  }
                  acc[i * rn + j] = sum
                }
              }
              smem.barrier(rm * rn, rm * rn)
              barriers_hit = barriers_hit + 1
              k0 = k0 + bk
            }
            shared_reads = shared_reads + smem.reads
            shared_writes = shared_writes + smem.writes
          } else {
            for i in 0..<rm {
              for j in 0..<rn {
                let mut sum = 0.0
                for kk in 0..<k {
                  sum = sum + a[(r0 + i) * k + kk] * b[kk * n + c0 + j]
                }
                acc[i * rn + j] = sum
              }
            }
          }
          for i in 0..<rm {
            for j in 0..<rn {
              c[(r0 + i) * n + c0 + j] = acc[i * rn + j]
            }
          }
        }
      }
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
      let q = inputs[0]
      let k_mat = inputs[1]
      let v = inputs[2]
      let out = Array::make(seq_len * head_dim, 0.0)
      let scale = 1.0 / head_dim.to_double().sqrt()
      for i in 0..<seq_len {
        workgroups_run = workgroups_run + 1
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
          out[i * head_dim + d] = acc
        }
      }
      [out]
    }
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads~, kv_heads~, window~) => {
      let q = inputs[0]
      let k_mat = inputs[1]
      let v = inputs[2]
      let out = Array::make(q_heads * seq_len * head_dim, 0.0)
      let scale = 1.0 / head_dim.to_double().sqrt()
      let q_stride = seq_len * head_dim
      for h in 0..<q_heads {
        let kv_h = h * kv_heads / q_heads
        let q_base = h * q_stride
        let kv_base = kv_h * q_stride
        for i in 0..<seq_len {
          workgroups_run = workgroups_run + 1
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
                q[q_base + i * head_dim + d] * k_mat[kv_base + j * head_dim + d]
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
            out[q_base + i * head_dim + d] = acc
          }
        }
      }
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
      let bm = if spec.workgroup.0 <= 0 { 16 } else { spec.workgroup.0 }
      let bn = if spec.workgroup.1 <= 0 { 16 } else { spec.workgroup.1 }
      let wg_m = (m + bm - 1) / bm
      let wg_n = (n + bn - 1) / bn
      for wm in 0..<wg_m {
        for wn in 0..<wg_n {
          workgroups_run = workgroups_run + 1
          let r0 = wm * bm
          let c0 = wn * bn
          let rm = if r0 + bm <= m { bm } else { m - r0 }
          let rn = if c0 + bn <= n { bn } else { n - c0 }
          for i in 0..<rm {
            for j in 0..<rn {
              let mut sum = 0.0
              for kk in 0..<k {
                let b_idx = kk * n + c0 + j
                let g = b_idx / gs
                let sc = if g < scales.length() { scales[g] } else { 1.0 }
                let w = @kernel.quantize_scalar(b_q[b_idx], weight_dtype) * sc
                sum = sum + a[(r0 + i) * k + kk] * w
              }
              c[(r0 + i) * n + c0 + j] = sum
            }
          }
        }
      }
      [c]
    }
    Reindex(out_len~, index_map~, op~) => {
      let src = inputs[0]
      let rhs = if inputs.length() > 1 { inputs[1] } else { src }
      let out = Array::make(out_len, 0.0)
      let wg = if spec.workgroup.0 <= 0 { 64 } else { spec.workgroup.0 }
      let num_wgs = (out_len + wg - 1) / wg
      for w in 0..<num_wgs {
        workgroups_run = workgroups_run + 1
        let base = w * wg
        let active = if base + wg <= out_len { wg } else { out_len - base }
        for t in 0..<active {
          let idx = base + t
          let src_idx = index_map[idx]
          let av = if src_idx >= 0 && src_idx < src.length() {
            src[src_idx]
          } else {
            0.0
          }
          let bv = if inputs.length() > 1 { rhs[idx] } else { av }
          out[idx] = eval_elem(op, av, bv)
        }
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
  }

  (
    outputs,
    {
      workgroups_run,
      barriers_hit,
      shared_reads,
      shared_writes,
      max_shared_used,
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
fn nd_output_shape(spec : @kernel.KernelSpec, flat_len : Int32) -> Array[Int32] {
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
