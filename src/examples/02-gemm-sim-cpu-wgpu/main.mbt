// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn main {
  try {
    let spec = @moontile.gemm_spec("gemm_2x2", m=2, n=2, k=3, staged=true)
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    let sim = @moontile.SimBackend::new()
    let cpu = @moontile.CpuBackend::new(threads=2)
    let sim_out = sim.execute(spec, [a, b])[0]
    let cpu_out = cpu.execute(spec, [a, b])[0]
    let wgsl = @moontile.emit_wgsl(spec)
    let mem = @memory.Backend::new()
    let device = @moonwgpu.Instance::new(backend=mem)
      .request_adapter()
      .request_device()
    let gpu = @moontile.WgpuBackend::new(device, adapter_name="memory-hal")
    let gpu_out = gpu.execute(spec, [a, b])[0]
    println(
      "sim_len=\{sim_out.length()} cpu_len=\{cpu_out.length()} wgsl_len=\{wgsl.length()} gpu_len=\{gpu_out.length()}",
    )
  } catch {
    err => println("error: \{err}")
  }
}
