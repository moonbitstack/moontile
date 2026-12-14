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
