// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Construct a parallel associative prefix scan kernel specification over
/// `rows × cols`. Supports `Add`, `Mul`, `Max`, `Min`, and first-order linear
/// recurrence `Affine` pairs `(a_t, b_t)` (`y_t = a_t * y_{t-1} + b_t`).
pub fn assoc_scan_spec(
  name : String,
  rows~ : Int32,
  cols~ : Int32,
  scan_op~ : ScanOp = ScanOp::Add,
  staged~ : Bool = true,
) -> KernelSpec {
  let wg = if cols < 1 { 1 } else if cols < 64 { cols } else { 64 }
  let len = rows * cols
  let inputs : Array[BufferDesc] = match scan_op {
    Affine =>
      [
        { name: "a", len, read_only: true, },
        { name: "b", len, read_only: true, },
      ]
    _ => [{ name: "x", len, read_only: true, }]
  }
  let tier = if staged {
    Staged(block=[wg], stages=1, shared_bytes=cols * 8, swizzle=None)
  } else {
    Auto(block=[wg])
  }
  {
    name,
    tier,
    op: AssocScan(rows~, cols~, scan_op~),
    inputs,
    outputs: [{ name: "out", len, read_only: false, }],
    workgroup: (wg, 1, 1),
  }
}

///|
/// Construct a chunked state-space model (`Mamba-2` SSD) linear recurrence scan
/// specification. Inputs are `a` (decay factors, length `seq_len * state_dim`)
/// and `bx` (projected input `B * x`, length `seq_len * state_dim`); output is
/// hidden state `h` (length `seq_len * state_dim`).
pub fn chunk_ssm_spec(
  name : String,
  seq_len~ : Int32,
  state_dim~ : Int32,
  chunk_size~ : Int32 = 64,
  staged~ : Bool = true,
) -> KernelSpec {
  let cs = if chunk_size < 1 { 16 } else { chunk_size }
  let len = seq_len * state_dim
  let wg = if state_dim < 1 {
    1
  } else if state_dim < 64 {
    state_dim
  } else {
    64
  }
  let tier = if staged {
    Staged(block=[wg], stages=2, shared_bytes=cs * 8, swizzle=None)
  } else {
    Auto(block=[wg])
  }
  {
    name,
    tier,
    op: ChunkSsm(seq_len~, state_dim~, chunk_size=cs),
    inputs: [
      { name: "a", len, read_only: true, },
      { name: "bx", len, read_only: true, },
    ],
    outputs: [{ name: "out", len, read_only: false, }],
    workgroup: (wg, 1, 1),
  }
}

///|
/// Combine two affine recurrence pairs `(a1, b1) o (a0, b0) = (a1 * a0, a1 * b0 + b1)`.
pub fn affine_combine(
  left : (Double, Double),
  right : (Double, Double),
) -> (Double, Double) {
  (right.0 * left.0, right.0 * left.1 + right.1)
}

///|
/// Exact parallel-equivalent prefix scan helper used by `SimBackend` and `CpuBackend`.
pub fn eval_assoc_scan(
  rows : Int32,
  cols : Int32,
  scan_op : ScanOp,
  inputs : Array[Array[Double]],
) -> Array[Double] {
  let out = Array::make(rows * cols, 0.0)
  for r in 0..<rows {
    let base = r * cols
    match scan_op {
      Add => {
        let mut acc = 0.0
        for c in 0..<cols {
          acc = acc + inputs[0][base + c]
          out[base + c] = acc
        }
      }
      Mul => {
        let mut acc = 1.0
        for c in 0..<cols {
          acc = acc * inputs[0][base + c]
          out[base + c] = acc
        }
      }
      Max => {
        let mut acc = inputs[0][base]
        for c in 0..<cols {
          let v = inputs[0][base + c]
          if v > acc {
            acc = v
          }
          out[base + c] = acc
        }
      }
      Min => {
        let mut acc = inputs[0][base]
        for c in 0..<cols {
          let v = inputs[0][base + c]
          if v < acc {
            acc = v
          }
          out[base + c] = acc
        }
      }
      Affine => {
        let a = inputs[0]
        let b = inputs[1]
        let mut state = 0.0
        for c in 0..<cols {
          state = a[base + c] * state + b[base + c]
          out[base + c] = state
        }
      }
    }
  }
  out
}

///|
/// Chunked SSD state-space scan: computes intra-chunk affine summaries in
/// blocks of `chunk_size` and scans chunk carry states across chunks.
pub fn eval_chunk_ssm(
  seq_len : Int32,
  state_dim : Int32,
  chunk_size : Int32,
  a : Array[Double],
  bx : Array[Double],
) -> Array[Double] {
  let out = Array::make(seq_len * state_dim, 0.0)
  let cs = if chunk_size < 1 { 1 } else { chunk_size }
  for d in 0..<state_dim {
    let mut carry = 0.0
    let mut t0 = 0
    while t0 < seq_len {
      let t1 = if t0 + cs <= seq_len { t0 + cs } else { seq_len }
      // Phase 1: intra-chunk local scan starting from zero state.
      let mut local_a = 1.0
      let mut local_b = 0.0
      for t in t0..<t1 {
        let idx = t * state_dim + d
        let at = a[idx]
        let bt = bx[idx]
        local_a = at * local_a
        local_b = at * local_b + bt
        // Phase 2: apply incoming chunk carry immediately in O(1).
        out[idx] = local_a * carry + local_b
      }
      // Update carry state for the next chunk.
      carry = local_a * carry + local_b
      t0 = t1
    }
  }
  out
}
