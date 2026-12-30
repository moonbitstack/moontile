// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Lower and execute a Triton-style `TileProgram` on the CPU backend.
pub fn cpu_exec_program(
  prog : @kernel.TileProgram,
  inputs : Array[Array[Double]],
) -> Array[Double] raise @kernel.Refused {
  @kernel.eval_program(prog, inputs)
}

///|
/// Parallel CPU execution of FlashAttention-3 online rescaling softmax with
/// causal mask, sliding window, GQA/MQA, ALiBi slope, optional `PagedKv` table,
/// and FP8 block scaling.
pub fn cpu_flash_attn3(
  threads : Int32,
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
) -> Array[Double] raise {
  if q_heads <= 0 || seq_len <= 0 || head_dim <= 0 {
    return []
  }
  let q = inputs[0]
  let k_mat = inputs[1]
  let v = inputs[2]
  let page_table = if paged_kv && inputs.length() > 3 { inputs[3] } else { [] }
  let q_stride = seq_len * head_dim
  let total_rows = q_heads * seq_len
  let tile_bytes = head_dim * 8
  let out_buf = @slice.MutByteSlice::alloc(total_rows * tile_bytes)
  let scale = fp8_scale / head_dim.to_double().sqrt()
  let ps = if page_size < 1 { 16 } else { page_size }
  let num_pages = (seq_len + ps - 1) / ps
  let knobs = @omp.Knobs::new(threads~)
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
          tile.put_f64(d * 8, o_i[d] / denom)
        }
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, q_heads * seq_len * head_dim)
}
