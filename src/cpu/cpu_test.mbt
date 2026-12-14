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
