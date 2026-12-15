# moontile

Cross-hardware hierarchical tile layout algebra, declarative spatial arrangement, and three-tier progressive tile kernel compiler for MoonBit.

## Packages

| Package | Responsibility |
|:--|:--|
| `layout` | Hierarchical CuTe `Layout` algebra (`Mode`/`Tuple`, `compose`, `complement`, `logical_divide`, `zipped_divide`, `tiled_divide`, `logical_product`, `tiled_product`, `left_inv`, `right_inv`, `Swizzle`, `Cube`), `SymDim`, and `@moonsmt` `QF_LIA` `verify_bijective` / `verify_bank_conflict_free`. |
| `arrange` | Declarative spatial tile arrangements (`tile`, zero-copy `slide`, `pad` with `Zero`/`Clamp`/`Reflect`/`Mask`, `expand`, `permute`, `zip`). |
| `kernel` | Three-tier `KernelTier` (`Auto`, `Staged`, `Raw`), `TileOp` (`Elementwise`, `Gemm`, `RmsNorm`, `Conv2d`, `FlashAttn`), `#tile.kernel(...)` parser, and open `pub(open) trait TileBackend`. |
| `sim` | Deterministic tile kernel simulator (`SimBackend`) with epoch-based `SharedMem` out-of-bounds, data-race, and barrier-deadlock detection. |
| `cpu` | Cache-tiled parallel CPU executor (`CpuBackend`) built on `@moondask/omp.dispatch_grid` and `@moonvar/slice.MutByteSlice`. |
| `wgpu` | Typed `@moonnaga/build` WGSL and SPIR-V codegen (`emit_naga`, `emit_wgsl`, `emit_spirv`), `WgpuBackend`, and `autotune`. |
| `laws` | Formal SMT-checked linear invariants (`tile_span_end`, `padded_size`, `stage_ring_slot`, `clamp_workgroup_size`). |

## Usage

```mbt
test "layout SMT bijectivity and arrange tiling" {
  let layout = @moontile.compact([4, 8])
  assert_true(@moontile.verify_bijective(layout))
  let arr = @moontile.Arrange::from_shape([4, 6]).tile([2, 3])
  assert_eq(arr.resolve([1, 1, 0, 2]), (20, true))
}
```

```mbt
test "sim and cpu agree on staged GEMM" {
  let spec = @moontile.gemm_spec("gemm", m=2, n=2, k=3, staged=true)
  let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
  let sim = @moontile.SimBackend::new()
  let cpu = @moontile.CpuBackend::new(threads=2)
  assert_eq(sim.execute(spec, [a, b]), cpu.execute(spec, [a, b]))
}
```

```mbt
test "sym simplify, fp4, codegen, and execute_nd" {
  let sym = @moontile.SymDim::Mul(@moontile.SymDim::Param("M"), @moontile.SymDim::Const(1)).simplify()
  assert_eq(sym, @moontile.SymDim::Param("M"))
  let packed = @kernel.pack_fp4_tile([0.5, 1.5])
  assert_eq(@kernel.unpack_fp4_tile(packed[:], 2).length(), 2)
  let code = @kernel.generate_kernel_specs(
    "kernel.mbt",
    "#tile.kernel(tier=\"staged\", block=\"[16, 16]\")\npub fn gemm() -> Unit {}\n",
  )
  assert_true(code.contains("gemm_tile_attr"))
  let spec = @moontile.gemm_spec("gemm", m=2, n=2, k=2)
  let a = @moonvec.from_doubles([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @moonvec.from_doubles([5.0, 6.0, 7.0, 8.0], [2, 2])
  let sim = @moontile.SimBackend::new().execute_nd(spec, [a, b])
  let cpu = @moontile.CpuBackend::new(threads=2).execute_nd(spec, [a, b])
  assert_eq(sim[0].to_doubles(), cpu[0].to_doubles())
}
```

## Conformance

- Formal layout bijectivity (`verify_bijective`) and shared-memory bank conflict checks (`verify_bank_conflict_free`) run via `moonsmt` `QF_LIA`.
- Pure arithmetic invariants in `src/laws` are proved via `moon prove src/laws` (Z3).
- Differential tests cross-check `CpuBackend` and live Vulkan `lavapipe` `WgpuBackend` execution (`MOONTILE_VULKAN_LIVE=1`) against `SimBackend`.

## Licence

Apache-2.0
