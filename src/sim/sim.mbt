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
