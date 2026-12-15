// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn main {
  try {
    // 1. SymDim::simplify
    let expr = @layout.SymDim::Add(
      @layout.SymDim::Mul(@layout.SymDim::Param("M"), @layout.SymDim::Const(1)),
      @layout.SymDim::Mul(@layout.SymDim::Param("N"), @layout.SymDim::Const(0)),
    )
    let simplified = expr.simplify()
    let is_m = simplified == @layout.SymDim::Param("M")
    println("sym simplify: \{is_m}")

    // 2. TileDType / FP4 pack & unpack
    let vals = [0.5, 1.5, -2.0, 0.0]
    let packed = @kernel.pack_fp4_tile(vals)
    let unpacked = @kernel.unpack_fp4_tile(packed[:], vals.length())
    println(
      "fp4 bits=\{@kernel.TileDType::Fp4E2M1.bits()} packed=\{packed.length()}B unpacked=\{unpacked.length()}",
    )

    // 3. TileKernelGenerator via generate_kernel_specs
    let src = "#tile.kernel(tier=\"staged\", block=\"[16, 16]\", stages=\"2\")\npub fn gemm() -> Unit {}\n"
    let generated = @kernel.generate_kernel_specs("kernel.mbt", src)
    println("codegen chars: \{generated.length()}")

    // 4. execute_nd with @moonvec.NDArray on SimBackend and CpuBackend
    let spec = @kernel.gemm_spec("gemm", m=2, n=2, k=2)
    let a = @moonvec.from_doubles([1.0, 2.0, 3.0, 4.0], [2, 2])
    let b = @moonvec.from_doubles([5.0, 6.0, 7.0, 8.0], [2, 2])
    let sim_out = @sim.SimBackend::new().execute_nd(spec, [a, b])
    let cpu_out = @cpu.CpuBackend::new(threads=2).execute_nd(spec, [a, b])
    println(
      "execute_nd agree: \{sim_out[0].to_doubles() == cpu_out[0].to_doubles()}",
    )
  } catch {
    err => {
      let msg = err.to_string()
      println("error: \{msg}")
    }
  }
}
