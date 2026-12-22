// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn assert_close(
  got : Array[Double],
  want : Array[Double],
  tol~ : Double = 1.0e-12,
) -> Unit raise {
  assert_eq(got.length(), want.length())
  for i in 0..<got.length() {
    let diff = (got[i] - want[i]).abs()
    if diff > tol {
      fail("index \{i}: got \{got[i]}, want \{want[i]} (diff=\{diff})")
    }
  }
}

///|
test "CpuBackend matches SimBackend across Elementwise, Gemm, RmsNorm, Conv2d, FlashAttn" {
  let sim = @sim.SimBackend::new()
  let cpu = @cpu.CpuBackend::new(threads=2)

  // Elementwise Fma
  let e_spec = @kernel.elementwise_spec("fma", @kernel.Fma(2.5, -1.0), 10)
  let e_in = [[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]
  assert_close(cpu.execute(e_spec, e_in)[0], sim.execute(e_spec, e_in)[0])

  // Non-multiple GEMM 5x7x6
  let a = Array::makei(35, fn(i) { (i % 5 + 1).to_double() * 0.5 })
  let b = Array::makei(42, fn(i) { (i % 7 + 1).to_double() * 0.25 })
  let g_spec = @kernel.gemm_spec("gemm_5x7", m=5, n=7, k=6)
  assert_close(cpu.execute(g_spec, [a, b])[0], sim.execute(g_spec, [a, b])[0])

  // RmsNorm
  let x = [1.0, 2.0, 3.0, 4.0, -1.0, 0.5]
  let w = [1.0, 1.5, 0.5]
  let r_spec = @kernel.rmsnorm_spec("rms", rows=2, cols=3)
  assert_close(cpu.execute(r_spec, [x, w])[0], sim.execute(r_spec, [x, w])[0])

  // Conv2d with pad=1
  let img = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
    16.0,
  ]
  let kern = [1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, -1.0]
  let c_spec = @kernel.conv2d_spec("conv", h=4, w=4, kh=3, kw=3, pad=1)
  assert_close(
    cpu.execute(c_spec, [img, kern])[0],
    sim.execute(c_spec, [img, kern])[0],
  )

  // FlashAttn
  let q = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
  let k = [1.0, 0.0, 0.5, 0.5, 0.0, 1.0]
  let v = [2.0, 1.0, 0.0, 3.0, 1.0, -1.0]
  let f_spec = @kernel.flash_attn_spec("attn", seq_len=3, head_dim=2)
  assert_close(
    cpu.execute(f_spec, [q, k, v])[0],
    sim.execute(f_spec, [q, k, v])[0],
  )
}

///|
test "CpuBackend and SimBackend match on FlashAttnEx, Rope, Softmax, MatMulQuant, Reindex, and f32/bf16" {
  let sim = @sim.SimBackend::new()
  let cpu = @cpu.CpuBackend::new(threads=2)

  // FlashAttnEx causal + GQA (q_heads=2, kv_heads=1) + sliding window=2
  let q = [
    1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, -0.5, 0.2, 0.8, 0.9, 0.1, 1.0, -1.0, 0.3,
    0.7,
  ]
  let k = [1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 1.0]
  let v = [2.0, 1.0, 0.0, 3.0, 1.0, -1.0, 4.0, 0.5]
  let gqa = @kernel.flash_attn_spec(
    "gqa",
    seq_len=4,
    head_dim=2,
    causal=true,
    q_heads=2,
    kv_heads=1,
    window=2,
  )
  let gqa_sim = sim.execute(gqa, [q, k, v])[0]
  let gqa_cpu = cpu.execute(gqa, [q, k, v])[0]
  assert_close(gqa_cpu, gqa_sim)
  // At pos=0 with causal mask, attention can ONLY attend to pos=0 -> equals v[0]
  assert_close([gqa_cpu[0], gqa_cpu[1]], [2.0, 1.0])

  // Rope
  let rope = @kernel.rope_spec("rope", seq_len=3, head_dim=4)
  let rx = Array::makei(12, fn(i) { (i + 1).to_double() * 0.25 })
  assert_close(cpu.execute(rope, [rx])[0], sim.execute(rope, [rx])[0])

  // Softmax (staged)
  let sm = @kernel.softmax_spec("sm", rows=2, cols=3, staged=true)
  let sx = [1.0, 2.0, 3.0, -1.0, 0.0, 1.0]
  let sm_out = cpu.execute(sm, [sx])[0]
  assert_close(sm_out, sim.execute(sm, [sx])[0])
  assert_true((sm_out[0] + sm_out[1] + sm_out[2] - 1.0).abs() < 1.0e-12)

  // MatMulQuant matches dequantized dense GEMM reference
  let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let w_dense = [1.0, -2.0, 0.5, 3.0, -1.0, 2.5]
  let (b_q, scales) = @kernel.quantize_weight_blocks(
    w_dense[:],
    @kernel.Int8,
    group_size=3,
  )
  let w_ref = @kernel.dequantize_weight_blocks(b_q[:], scales[:], group_size=3)
  let qmm = @kernel.matmul_quant_spec(
    "qmm",
    m=2,
    n=2,
    k=3,
    weight_dtype=@kernel.Int8,
    group_size=3,
  )
  let gemm_ref = @kernel.gemm_spec("ref", m=2, n=2, k=3)
  let qmm_sim = sim.execute(qmm, [a, b_q, scales])[0]
  let qmm_cpu = cpu.execute(qmm, [a, b_q, scales])[0]
  let ref_out = sim.execute(gemm_ref, [a, w_ref])[0]
  assert_close(qmm_sim, ref_out, tol=1.0e-10)
  assert_close(qmm_cpu, ref_out, tol=1.0e-10)

  // Fused Reindex + ReindexReduce
  let arr = @arrange.Arrange::from_shape([2, 2]).pad(
    before=[0, 0],
    after=[1, 1],
    mode=Zero,
  )
  let rx_spec = @kernel.reindex_spec("rx", arr, @kernel.Scale(2.0))
  let src = [1.0, 2.0, 3.0, 4.0]
  assert_close(cpu.execute(rx_spec, [src])[0], sim.execute(rx_spec, [src])[0])
  let rr_spec = @kernel.reindex_reduce_spec(
    "rr",
    arr,
    rows=3,
    cols=3,
    @kernel.Scale(1.0),
    @kernel.Sum,
  )
  let rr_out = cpu.execute(rr_spec, [src])[0]
  assert_close(rr_out, sim.execute(rr_spec, [src])[0])
  assert_close(rr_out, [3.0, 7.0, 0.0])

  // execute_f32 and execute_bf16 fast paths
  let g2 = @kernel.gemm_spec("g_f32", m=2, n=5, k=3)
  let af = a.map(fn(v) { Float::from_double(v) })
  let bf = Array::makei(15, fn(i) { Float::from_double((i + 1).to_double()) })
  let cf = cpu.execute_f32(g2, [af, bf])[0]
  assert_eq(cf.length(), 10)
  let c_bf16 = cpu.execute_bf16(gemm_ref, [a, w_ref])[0]
  assert_eq(c_bf16.length(), 4)
}
