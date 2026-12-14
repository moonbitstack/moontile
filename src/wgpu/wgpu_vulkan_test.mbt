// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "WgpuBackend executes Elementwise and Gemm on live Vulkan lavapipe matching SimBackend" {
  let live = @env.get_env_var("MOONTILE_VULKAN_LIVE") is Some(_)
  let vk = @vulkan.open()
  if !vk.available() {
    if live {
      abort(
        "MOONTILE_VULKAN_LIVE is set but Vulkan is unavailable: " + vk.reason(),
      )
    }
    return
  }
  let adapter = @moonwgpu.Instance::new(backend=vk).request_adapter()
  let device = adapter.request_device()
  let gpu = @wgpu.WgpuBackend::new(device, adapter_name=adapter.info().device)
  let sim = @sim.SimBackend::new()

  try {
    // 1. Elementwise Add
    let add_spec = @kernel.elementwise_spec("vk_add", @kernel.Add, 8, block=4)
    let a = [1.0, 2.0, 3.0, 4.0, -5.0, 6.5, 7.25, 8.0]
    let b = [10.0, 20.0, 30.0, 40.0, 5.0, -1.5, 0.75, 2.0]
    let got_add = gpu.execute(add_spec, [a, b])[0]
    let want_add = sim.execute(add_spec, [a, b])[0]
    for i in 0..<8 {
      assert_true((got_add[i] - want_add[i]).abs() < 1.0e-4)
    }

    // 2. Elementwise Relu
    let relu_spec = @kernel.elementwise_spec(
      "vk_relu",
      @kernel.Relu,
      6,
      block=4,
    )
    let x = [-3.0, -0.5, 0.0, 1.5, 4.0, -2.0]
    let got_relu = gpu.execute(relu_spec, [x])[0]
    let want_relu = sim.execute(relu_spec, [x])[0]
    for i in 0..<6 {
      assert_true((got_relu[i] - want_relu[i]).abs() < 1.0e-4)
    }

    // 3. Tiled Gemm 4x4x4
    let gemm_spec = @kernel.gemm_spec(
      "vk_gemm",
      m=4,
      n=4,
      k=4,
      block_m=2,
      block_n=2,
    )
    let ma = Array::makei(16, fn(i) { (i % 4 + 1).to_double() })
    let mb = Array::makei(16, fn(i) { ((i + 1) % 5).to_double() })
    let got_gemm = gpu.execute(gemm_spec, [ma, mb])[0]
    let want_gemm = sim.execute(gemm_spec, [ma, mb])[0]
    for i in 0..<16 {
      assert_true((got_gemm[i] - want_gemm[i]).abs() < 1.0e-3)
    }

    // 4. Autotune across 2 block sizes
    let gemm_4 = @kernel.gemm_spec(
      "vk_gemm_4x4",
      m=4,
      n=4,
      k=4,
      block_m=4,
      block_n=4,
    )
    let tuned = @wgpu.autotune(
      device,
      [gemm_spec, gemm_4],
      [ma, mb],
      adapter_name=adapter.info().device,
      trials=1,
    )
    assert_eq(tuned.timings.length(), 2)
  } catch {
    err => fail("vulkan error: " + Show::to_string(err))
  }
  vk.close()
}
