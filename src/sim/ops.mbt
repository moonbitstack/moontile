// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
fn sim_flash_attn3(
  seq_len : Int32,
  head_dim : Int32,
  causal : Bool,
  q_heads : Int32,
  kv_heads : Int32,
  window : Int32,
  alibi_slope : Double,
  page_size : Int32,
  paged_kv : Bool,
  fp8_scale : Double,
  inputs : Array[Array[Double]],
) -> (Array[Double], Int32) {
  let q = inputs[0]
  let k_mat = inputs[1]
  let v = inputs[2]
  let page_table = if paged_kv && inputs.length() > 3 { inputs[3] } else { [] }
  let out = Array::make(q_heads * seq_len * head_dim, 0.0)
  let scale = fp8_scale / head_dim.to_double().sqrt()
  let q_stride = seq_len * head_dim
  let ps = if page_size < 1 { 16 } else { page_size }
  let num_pages = (seq_len + ps - 1) / ps
  let mut wgs = 0
  for h in 0..<q_heads {
    let kv_h = h * kv_heads / q_heads
    let q_base = h * q_stride
    let kv_base = kv_h * q_stride
    for i in 0..<seq_len {
      wgs = wgs + 1
      // Online rescaling FlashAttention-3 state (m_i, l_i, O_i) — O(head_dim) memory!
      let mut m_i = -1.0e30
      let mut l_i = 0.0
      let o_i = Array::make(head_dim, 0.0)
      for j in 0..<seq_len {
        let masked_causal = causal && j > i
        let dist = if i >= j { i - j } else { j - i }
        let masked_window = window > 0 && dist >= window
        if masked_causal || masked_window {
          continue
        }
        let phys_j = if paged_kv && page_table.length() > 0 {
          let blk = j / ps
          let off = j % ps
          let phys_blk = if blk < page_table.length() {
            page_table[blk].to_int()
          } else {
            blk
          }
          let clamped = if phys_blk < 0 {
            0
          } else if phys_blk >= num_pages {
            num_pages - 1
          } else {
            phys_blk
          }
          let pj = clamped * ps + off
          if pj < seq_len {
            pj
          } else {
            j
          }
        } else {
          j
        }
        let mut dot = 0.0
        for d in 0..<head_dim {
          dot = dot +
            q[q_base + i * head_dim + d] *
            k_mat[kv_base + phys_j * head_dim + d]
        }
        let bias = if alibi_slope != 0.0 {
          -alibi_slope * dist.to_double()
        } else {
          0.0
        }
        let s = dot * scale + bias
        let m_new = if s > m_i { s } else { m_i }
        let alpha = @math.exp(m_i - m_new)
        let p_j = @math.exp(s - m_new)
        l_i = l_i * alpha + p_j
        for d in 0..<head_dim {
          o_i[d] = o_i[d] * alpha + p_j * v[kv_base + phys_j * head_dim + d]
        }
        m_i = m_new
      }
      let denom = if l_i == 0.0 { 1.0 } else { l_i }
      for d in 0..<head_dim {
        out[q_base + i * head_dim + d] = o_i[d] / denom
      }
    }
  }
  (out, wgs)
}

///|
fn sim_gemm(
  config : SimConfig,
  staged : Bool,
  swizzle_opt : @layout.Swizzle?,
  workgroup : (Int32, Int32, Int32),
  m : Int32,
  n : Int32,
  k : Int32,
  inputs : Array[Array[Double]],
) -> (Array[Double], Int32, Int32, Int32, Int32, Int32, Int32, Int32) raise @kernel.Refused {
  let a = inputs[0]
  let b = inputs[1]
  let c = Array::make(m * n, 0.0)
  let bm = if workgroup.0 <= 0 { 16 } else { workgroup.0 }
  let bn = if workgroup.1 <= 0 { 16 } else { workgroup.1 }
  let bk = 16
  let wg_m = (m + bm - 1) / bm
  let wg_n = (n + bn - 1) / bn
  let mut wgs = 0
  let mut barriers = 0
  let mut reads = 0
  let mut writes = 0
  let mut max_shared = 0
  let mut conflicts = 0
  let mut sg_barriers = 0
  for wm in 0..<wg_m {
    for wn in 0..<wg_n {
      wgs = wgs + 1
      let r0 = wm * bm
      let c0 = wn * bn
      let rm = if r0 + bm <= m { bm } else { m - r0 }
      let rn = if c0 + bn <= n { bn } else { n - c0 }
      let acc = Array::make(rm * rn, 0.0)
      if staged {
        let smem_len = bm * bk + bk * bn
        if smem_len > max_shared {
          max_shared = smem_len
        }
        let smem = SharedMem::new(smem_len, config~)
        let b_off = bm * bk
        let mut k0 = 0
        while k0 < k {
          let rk = if k0 + bk <= k { bk } else { k - k0 }
          for i in 0..<rm {
            for kk in 0..<rk {
              let raw_idx = i * bk + kk
              let s_idx = match swizzle_opt {
                Some(sw) => {
                  let v = sw.apply(raw_idx)
                  if v >= 0 && v < smem_len {
                    v
                  } else {
                    raw_idx
                  }
                }
                None => raw_idx
              }
              smem.write(i * bn, s_idx, a[(r0 + i) * k + k0 + kk])
            }
          }
          for kk in 0..<rk {
            for j in 0..<rn {
              smem.write(j, b_off + kk * bn + j, b[(k0 + kk) * n + c0 + j])
            }
          }
          if config.track_bank_conflicts && rm > 1 {
            let wave_addrs : Array[Int32] = []
            for i in 0..<rm {
              let raw_idx = i * bk
              let s_idx = match swizzle_opt {
                Some(sw) => sw.apply(raw_idx)
                None => raw_idx
              }
              wave_addrs.push(s_idx)
            }
            ignore(smem.count_wave_conflicts(wave_addrs[:]))
          }
          smem.barrier(rm * rn, rm * rn)
          barriers = barriers + 1
          for i in 0..<rm {
            for j in 0..<rn {
              let mut sum = acc[i * rn + j]
              let tid = i * rn + j
              for kk in 0..<rk {
                let raw_a = i * bk + kk
                let s_a = match swizzle_opt {
                  Some(sw) => {
                    let v = sw.apply(raw_a)
                    if v >= 0 && v < smem_len {
                      v
                    } else {
                      raw_a
                    }
                  }
                  None => raw_a
                }
                sum = sum +
                  smem.read(tid, s_a) * smem.read(tid, b_off + kk * bn + j)
              }
              acc[i * rn + j] = sum
            }
          }
          smem.barrier(rm * rn, rm * rn)
          barriers = barriers + 1
          k0 = k0 + bk
        }
        reads = reads + smem.reads
        writes = writes + smem.writes
        conflicts = conflicts + smem.bank_conflicts
        sg_barriers = sg_barriers + smem.subgroup_barriers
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
  (c, wgs, barriers, reads, writes, max_shared, conflicts, sg_barriers)
}

///|
fn nd_output_shape(spec : @kernel.KernelSpec, flat_len : Int32) -> Array[Int32] {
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
