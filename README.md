<p>
  <img src="docs/assets/logo.svg" width="56" height="56" alt="moontile">
</p>

# moontile

**Cross-hardware hierarchical tile layout algebra, declarative spatial arrangement, and a three-tier progressive kernel compiler for MoonBit.**

<p>
  <a href="https://moonbitstack.github.io/moontile/"><b>Homepage</b></a> &middot;
  <a href="https://moonbitstack.github.io/moontile/guide.html"><b>Guide</b></a> &middot;
  <a href="https://moonbitstack.github.io/moontile/api.html"><b>API reference</b></a> &middot;
  <a href="https://moonbitstack.github.io/moontile/lab.html"><b>Studio</b></a> &middot;
  <a href="https://mooncakes.io/docs/moonbitstack/moontile"><b>mooncakes.io</b></a>
</p>

`moontile` describes a tile once and runs it everywhere. Shapes and strides compose into a
`Layout`; arrangements resolve logical coordinates to linear offsets and in-bounds flags; the
solver proves the mapping is a bijection and that swizzles are bank-conflict free; and a single
`KernelSpec` lowers to a deterministic simulator, a cache-tiled parallel CPU executor, or typed
WGSL and SPIR-V on the GPU.

## Install

```text
moon add moonbitstack/moontile
```

```mbt
test "layout algebra and SMT checks" {
  let layout = @moontile.compact([4, 8])
  assert_true(@moontile.verify_bijective(layout))
  assert_eq(layout.strides(), [8, 1])
  let sw = @layout.Swizzle::new(1, 1, 1)
  let cube = @layout.Cube::new(@moontile.mode(size=32, stride=1), swizzle=sw)
  assert_true(@moontile.verify_bank_conflict_free(cube, banks=4, group_size=4))
}
```

## Arrange space

`Arrange` is a declarative value over a dense base shape: tile, zero-copy slide, pad with
`Zero` / `Clamp` / `Reflect` / `Mask`, expand, permute, and zip. Every arrangement resolves a
logical coordinate to `(offset, in_bounds)`.

```mbt
test "spatial arrangements resolve coordinates" {
  let arr = @moontile.Arrange::from_shape([4, 8]).tile([2, 4])
  assert_eq(arr.resolve([1, 0, 1, 3]), (23, true))
  let padded = @moontile.Arrange::from_shape([2, 2]).pad(
    before=[1, 1],
    after=[1, 1],
    mode=@arrange.PadMode::Mask,
  )
  assert_eq(padded.resolve([0, 0]), (0, false))
}
```

## One spec, three tiers

| Tier | What it gives you |
|:--|:--|
| `Auto(block)` | Portable block-level SPMD kernels with automatic block mapping. |
| `Staged(block, stages, shared_bytes, swizzle)` | Explicit Global / Shared / Fragment spaces, async copies, swizzled banks, and a double-buffered stage ring. |
| `Raw(wgsl, entry, workgroup)` | Hand-written WGSL or SIMD mounted behind the same `KernelSpec` signature and timed by the autotuner. |

```mbt
test "sim and cpu agree on a staged GEMM" {
  let spec = @moontile.gemm_spec("gemm", m=2, n=2, k=3, staged=true)
  let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
  let sim = @moontile.SimBackend::new()
  let cpu = @moontile.CpuBackend::new(threads=2)
  assert_eq(sim.execute(spec, [a, b]), cpu.execute(spec, [a, b]))
}
```

The simulator runs workgroup by workgroup and reports bounds, data-race, and barrier-deadlock
hazards before a GPU ever sees the kernel. `emit_wgsl` lowers the typed IR to validated WGSL,
while `@kernel` parses `#tile.kernel(...)` attributes, packs FP4 tiles, and generates kernel
spec declarations.

```mbt
test "WGSL emission, FP4, and symbolic dims" {
  let spec = @moontile.gemm_spec("gemm", m=4, n=8, k=4, block_m=2, block_n=4, staged=true)
  let wgsl = @moontile.emit_wgsl(spec)
  assert_true(wgsl.contains("workgroup_size(2, 4, 1)"))
  let packed = @kernel.pack_fp4_tile([0.5, 1.5, -2.0, 0.0])
  assert_eq(@kernel.unpack_fp4_tile(packed[:], 4).length(), 4)
  let sym = @layout.SymDim::Add(
    @layout.SymDim::Mul(@layout.SymDim::Param("M"), @layout.SymDim::Const(2)),
    @layout.SymDim::Const(0),
  ).simplify()
  assert_eq(sym, @layout.SymDim::Mul(@layout.SymDim::Param("M"), @layout.SymDim::Const(2)))
}
```

## Packages

| Package | Responsibility |
|:--|:--|
| `layout` | Hierarchical `Layout` algebra (`Mode`, `Tuple`, `compose`, `complement`, `logical_divide`, `zipped_divide`, `tiled_divide`, `logical_product`, `tiled_product`, `left_inv`, `right_inv`), `Swizzle`, `Cube`, `SymDim`, and `moonsmt` `QF_LIA` predicates. |
| `arrange` | Declarative spatial arrangements (`tile`, zero-copy `slide`, `pad` with `Zero` / `Clamp` / `Reflect` / `Mask`, `expand`, `permute`, `zip`, `resolve`). |
| `kernel` | `KernelSpec`, `KernelTier`, `TileOp`, `TileDType` from `F64` to `Fp4E2M1`, `#tile.kernel` parsing, `TileKernelGenerator`, and FP4 packing. |
| `sim` | Deterministic simulator (`SimBackend`, `SharedMem`, `SimTrace`) with bounds, race, and barrier-deadlock detection. |
| `cpu` | Cache-tiled parallel executor (`CpuBackend`) dispatching the tile grid across threads. |
| `wgpu` | Typed `emit_naga` / `emit_wgsl` / `emit_spirv`, live `WgpuBackend`, and timing-driven `autotune`. |
| `laws` | Formally proved invariants: `tile_span_end`, `padded_size`, `stage_ring_slot`, `clamp_workgroup_size`. |
| `moontile` | Root facade re-exporting the whole toolchain behind one import. |

## Examples

The repository ships runnable examples:

- `src/examples/01-layout-smt` &mdash; layout bijectivity and bank-conflict checks.
- `src/examples/02-gemm-sim-cpu-wgpu` &mdash; one GEMM spec across simulator, CPU, and GPU (in-memory backend).
- `src/examples/03-sym-codegen-nd` &mdash; symbolic simplification, FP4 packing, code generation, and NDArray execution.
- `src/examples/browser` &mdash; the browser studio engine behind <https://moonbitstack.github.io/moontile/lab.html>.

## Verification

- `verify_bijective` and `verify_bank_conflict_free` discharge layout predicates through
  `moonsmt` (`QF_LIA`), including negative witnesses such as stride-0 broadcasts.
- `src/laws` carries machine-checked contracts proved with Z3 (`moon prove src/laws`).
- `SimBackend`, `CpuBackend`, and a live Vulkan `WgpuBackend` (lavapipe) are cross-checked
  element by element against the same specs.

## Conformance

CI verifies all targets on `ubuntu-26.04`, `macos-26`, and `windows-2025`, and runs a parallel `conformance` job covering `moon prove src/laws` formal invariants, `moon test` conformance suite.

## Licence

Apache-2.0
