---
name: moontile
description: Hierarchical CuTe tile layout algebra, spatial arrangement, 3-tier progressive tile kernels, deterministic race-checking sim, CPU OpenMP dispatch, and typed WGSL/SPIR-V GPU execution with autotuning for MoonBit.
---

# moontile

Use `moonbitstack/moontile` for portable tile layouts, spatial window/padding arrangements, and multi-backend compute kernels (`SimBackend`, `CpuBackend`, `WgpuBackend`).

## Quick Start

```mbt
test "layout, arrange, and sim" {
  let layout = @moontile.compact([4, 8])
  assert_true(@moontile.verify_bijective(layout))
  let spec = @moontile.gemm_spec("matmul", m=2, n=2, k=2, staged=true)
  let sim = @moontile.SimBackend::new()
  let out = sim.execute(spec, [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
  assert_eq(out[0], [19.0, 22.0, 43.0, 50.0])
}
```

## Guidelines

- Always verify custom layouts with `@moontile.verify_bijective` and `@moontile.verify_bank_conflict_free` before staging into shared memory.
- Run `SimBackend::run_traced` first to catch `OutOfBounds`, `RaceDetected`, or `BarrierDeadlock` hazards before dispatching on `CpuBackend` or `WgpuBackend`.
- Use `@moontile.emit_wgsl` / `@moontile.emit_spirv` for typed `@moonnaga` shader generation instead of manual WGSL string concatenation.
- Use `SymDim::simplify`, `@kernel.TileDType::Fp4E2M1` (`pack_fp4`/`unpack_fp4`), `@kernel.generate_kernel_specs` (`TileKernelGenerator`), and `execute_nd` with `@moonvec.NDArray` (`src/examples/03-sym-codegen-nd`):

```mbt
test "sym simplify, fp4, codegen, and execute_nd" {
  assert_eq(
    @moontile.SymDim::Add(@moontile.SymDim::Param("K"), @moontile.SymDim::Const(0)).simplify(),
    @moontile.SymDim::Param("K"),
  )
  assert_eq(@kernel.TileDType::Fp4E2M1.bits(), 4)
  let code = @kernel.generate_kernel_specs(
    "kernel.mbt",
    "#tile.kernel(tier=\"auto\")\npub fn op() -> Unit {}\n",
  )
  assert_true(code.contains("op_tile_attr"))
  let spec = @moontile.gemm_spec("gemm", m=2, n=2, k=2)
  let a = @moonvec.from_doubles([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @moonvec.from_doubles([5.0, 6.0, 7.0, 8.0], [2, 2])
  assert_eq(
    @moontile.SimBackend::new().execute_nd(spec, [a, b])[0].to_doubles(),
    [19.0, 22.0, 43.0, 50.0],
  )
}
```
