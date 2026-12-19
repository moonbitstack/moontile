#!/usr/bin/env python3
"""Generate docs/api.html from every package's pkg.generated.mbti and /// source comments.

Usage: python3 scripts/gen_api.py [--check]

The script rewrites docs/api.html and fills the generated markers
(`<!--gen:name-->value<!--/gen-->`) used by the static pages for the module
version, package count, and number of public declarations.
"""

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SRC = ROOT / "src"

PACKAGES = [
    ("moonbitstack/moontile", SRC, "moontile",
     "Root facade re-exporting the layout algebra, arrangement, kernel compiler, simulator, CPU backend, GPU backend, and proved laws."),
    ("moonbitstack/moontile/layout", SRC / "layout", "layout",
     "Hierarchical layout algebra: shapes and strides, compose, complement, logical divide and product, Swizzle, Cube, SymDim, and SMT predicates."),
    ("moonbitstack/moontile/arrange", SRC / "arrange", "arrange",
     "Declarative spatial arrangements over dense base shapes: tile, zero-copy slide, pad with masks, expand, permute, and zip."),
    ("moonbitstack/moontile/kernel", SRC / "kernel", "kernel",
     "Three-tier kernel IR: KernelSpec, KernelTier, TileOp, dtypes, #tile.kernel parsing, FP4 packing, and the tile kernel generator."),
    ("moonbitstack/moontile/sim", SRC / "sim", "sim",
     "Deterministic tile kernel simulator with shared-memory bounds, data-race, and barrier-deadlock detection."),
    ("moonbitstack/moontile/cpu", SRC / "cpu", "cpu",
     "Cache-tiled parallel CPU executor dispatching tile grids across threads, with NDArray entry points."),
    ("moonbitstack/moontile/wgpu", SRC / "wgpu", "wgpu",
     "Typed WGSL and SPIR-V emission through the IR builder, live GPU execution, and timing-driven autotuning."),
    ("moonbitstack/moontile/laws", SRC / "laws", "laws",
     "Executable formal laws for tile spans, padded sizes, stage ring slots, and workgroup limits, checked by Z3."),
]

ALIAS = {
    "layout": "moonbitstack/moontile/layout",
    "arrange": "moonbitstack/moontile/arrange",
    "kernel": "moonbitstack/moontile/kernel",
    "sim": "moonbitstack/moontile/sim",
    "cpu": "moonbitstack/moontile/cpu",
    "wgpu": "moonbitstack/moontile/wgpu",
    "laws": "moonbitstack/moontile/laws",
}

TYPE_DOCS = {
    "Layout": "Hierarchical layout value: a single `Mode(size, stride)` or a nested `Tuple` of layouts.",
    "Swizzle": "Bit-XOR address swizzle `(bits, base, shift)` used to avoid shared-memory bank conflicts.",
    "Cube": "Layout paired with an optional swizzle; the unit of bank-conflict analysis and swizzled addressing.",
    "SymDim": "Symbolic dimension expression over constants, named parameters, addition, multiplication, and ceiling division.",
    "Arrange": "Declarative arrangement over a dense base shape, built from tile, slide, pad, expand, permute, and zip steps.",
    "PadMode": "Boundary treatment for padded arrangement axes: Zero, Clamp, Reflect, or Mask.",
    "BufferDesc": "Description of a kernel input or output buffer: name, element count, and read-only flag.",
    "ElemOp": "Elementwise operation applied by an Elementwise kernel.",
    "KernelSpec": "Backend-independent kernel description: name, tier, tile operation, buffers, and workgroup shape.",
    "KernelTier": "Code generation tier: portable Auto blocks, explicit Staged pipelines, or a Raw escape hatch.",
    "MemorySpace": "Storage scope of a staged tile buffer: Global, Shared, or Fragment.",
    "ReduceKind": "Reduction operation kind: Sum, Max, or Min.",
    "TileAttr": "Parsed `#tile.kernel(...)` attribute: tier, block shape, and pipeline stage count.",
    "TileDType": "Tile element type from F64 down to 4-bit FP4 (E2M1).",
    "TileKernelGenerator": "AST generator that expands `#tile.kernel` declarations into kernel spec constants.",
    "TileOp": "Tile-level operation: Elementwise, Gemm, RmsNorm, Conv2d, or FlashAttn.",
    "TileBackend": "Open trait implemented by every kernel backend (simulator, CPU, and GPU).",
    "Refused": "Error raised when a kernel specification, attribute, or code generation request is invalid.",
    "SharedMem": "Simulated shared memory with per-epoch access tracking for bounds, race, and barrier checking.",
    "SimBackend": "Deterministic tile kernel simulator implementing TileBackend.",
    "SimConfig": "Simulator switches: bounds checking and data-race checking.",
    "SimTrace": "Counters recorded during a simulated run: workgroups, barriers, shared reads, shared writes, and peak usage.",
    "CpuBackend": "Cache-tiled parallel CPU executor implementing TileBackend.",
    "CandidateTiming": "One timed autotune candidate: name, workgroup, elapsed nanoseconds, and whether a timestamp query was used.",
    "TuneResult": "Outcome of an autotune sweep: winning candidate index, best spec, adapter name, and all timings.",
    "WgpuBackend": "Live GPU execution backend implementing TileBackend over a moonwgpu device.",
}

FN_DOCS = {
    # root facade
    "autotune": "Times each candidate KernelSpec on a moonwgpu device and returns the fastest TuneResult.",
    # layout
    "compact": "Builds a row-major layout for the given shape with contiguous strides.",
    "mode": "Builds a single Mode layout with the given size and stride.",
    "product": "Concatenates two layouts by summing their sizes and lowering the right strides.",
    "compose": "Composes outer layout `a` with inner layout `b`: `(a o b)(i) = a(b(i))`.",
    "complement": "Returns the missing modes that complete `a` into a contiguous covering up to the cotarget or cosize.",
    "logical_divide": "Logical divide `(a / b)`: tiles `a` by the domain of `b` and its complement.",
    "zipped_divide": "Zipped divide returning the tile layout and remainder layout as a pair.",
    "tiled_divide": "Tiled divide returning the tile and remainder layouts grouped in a tuple.",
    "logical_product": "Logical product tiling `a` across the domain of `b`.",
    "tiled_product": "Tiled product alias of logical_product.",
    "left_inv": "Left inverse mapping each linear index of `a` to its offset.",
    "right_inv": "Right inverse mapping each offset back to the smallest linear index, or `-1` when absent.",
    "verify_bijective": "Uses moonsmt (QF_LIA) to prove that distinct coordinates map to distinct offsets.",
    "verify_bank_conflict_free": "Checks that a group of consecutive lanes under a Cube hits distinct banks modulo `banks`.",
    "TileDType::bits": "Returns the bit width of the tile element type.",
    # layout methods
    "Layout::size": "Number of logical coordinates addressed by the layout.",
    "Layout::cosize": "Required storage size: one plus the largest offset produced by the layout.",
    "Layout::shape": "Shape of the layout flattened to one entry per mode.",
    "Layout::strides": "Strides of the layout flattened to one entry per mode.",
    "Layout::offset": "Maps a coordinate to its offset, raising Refused on rank mismatch or out-of-range indices.",
    "Layout::offset_of_index": "Maps a linear index to its offset in this layout.",
    "Layout::coalesce": "Merges adjacent modes whose strides are contiguous where possible.",
    "Layout::divide": "Splits the layout at `tile`, returning the tiled layout and its complement.",
    "Layout::to_string": "Formats the layout using its shape and stride summary.",
    "Swizzle::new": "Creates a swizzle with XOR `bits` anchored at `base` and shifted by `shift`.",
    "Swizzle::apply": "Applies the swizzle to an offset and returns the transformed address.",
    "Cube::new": "Pairs a layout with an optional swizzle.",
    "Cube::offset": "Maps a coordinate to its swizzled offset through the wrapped layout.",
    "Refused::message": "Returns a human-readable explanation of this refusal reason.",
    "SymDim::eval": "Evaluates a symbolic dimension with the supplied parameter map, raising Refused on unknown names.",
    "SymDim::simplify": "Simplifies constant arithmetic and drops algebraic identities in a symbolic dimension.",
    # arrange
    "Arrange::from_shape": "Creates an identity arrangement over a non-empty dense base shape.",
    "Arrange::tile": "Splits each axis into `(outer, inner)` modes; tile dims must divide the current shape.",
    "Arrange::slide": "Lifts zero-copy sliding windows over every axis with optional stride and dilation.",
    "Arrange::pad": "Adds `before` and `after` virtual elements per axis using the selected PadMode.",
    "Arrange::expand": "Broadcasts a size-1 axis to `factor` repetitions.",
    "Arrange::permute": "Reorders axes according to `order`, where new axis `i` reads old axis `order[i]`.",
    "Arrange::zip": "Combines two arrangements by concatenating their logical shapes.",
    "Arrange::resolve": "Resolves a logical coordinate into `(linear offset, in_bounds)`.",
    "Arrange::shape": "Returns the current logical shape after all arrangement steps.",
    "Arrange::rank": "Returns the current logical rank.",
    "Arrange::size": "Returns the number of logical elements addressed by the arrangement.",
    "Arrange::to_layout": "Materialises a purely affine arrangement as a Layout, or None when a Pad step is present.",
    # kernel
    "elementwise_spec": "Builds an Elementwise kernel spec over `len` elements with the given ElemOp.",
    "gemm_spec": "Builds a Gemm `C = A * B` kernel spec with block, stage, and optional swizzle settings.",
    "rmsnorm_spec": "Builds a row-wise RMSNorm kernel spec with optional epsilon and staging.",
    "conv2d_spec": "Builds a 2D convolution kernel spec over an `h × w` input with kernel, stride, and pad.",
    "flash_attn_spec": "Builds a FlashAttention kernel spec for `seq_len` positions and `head_dim` width.",
    "parse_tile_attr": "Parses a `#tile.kernel(...)` attribute into tier, block, and stages.",
    "parse_tile_decls": "Parses all `#tile.kernel` annotated declarations from a source string.",
    "generate_kernel_specs": "Generates kernel spec declarations for annotated functions in a MoonBit source string.",
    "quantize_scalar": "Quantizes one scalar to the representable grid of the given tile dtype.",
    "quantize_tile": "Quantizes a tile of scalars to the given tile dtype.",
    "pack_fp4_tile": "Packs doubles into 4-bit E2M1 values, two values per byte.",
    "unpack_fp4_tile": "Unpacks `count` FP4 values from a byte view back into doubles.",
    "TileKernelGenerator::generate": "Generator entry point used by moonast code generation.",
    # sim
    "SharedMem::new": "Allocates simulated shared memory of `len` doubles with the supplied checks.",
    "SharedMem::read": "Reads one element inside a thread epoch, tracking race and bounds hazards.",
    "SharedMem::write": "Writes one element inside a thread epoch, tracking race and bounds hazards.",
    "SharedMem::barrier": "Synchronises threads at a barrier and advances the shared-memory epoch.",
    "SimConfig::default": "Returns the default simulator switches: bounds checking and race checking enabled.",
    "SimBackend::new": "Creates a simulator backend with the supplied or default configuration.",
    "SimBackend::execute": "Executes a KernelSpec over flat double buffers and returns the output buffers.",
    "SimBackend::execute_nd": "Executes a KernelSpec directly over moonvec NDArray inputs and outputs.",
    "SimBackend::run_traced": "Executes a KernelSpec and returns both outputs and the accumulated SimTrace.",
    "SimBackend::name": "Returns the backend name, `sim`.",
    # cpu
    "CpuBackend::new": "Creates a CPU backend dispatching tiles across the requested number of threads.",
    "CpuBackend::execute": "Executes a KernelSpec over flat double buffers with cache-tiled parallel loops.",
    "CpuBackend::execute_nd": "Executes a KernelSpec directly over moonvec NDArray inputs and outputs.",
    "CpuBackend::name": "Returns the backend name, `cpu`.",
    # wgpu
    "emit_naga": "Builds and validates a moonnaga IR module for the kernel spec.",
    "emit_wgsl": "Emits validated WGSL text for the kernel spec.",
    "emit_spirv": "Emits validated Vulkan-compatible SPIR-V bytes for the kernel spec.",
    "WgpuBackend::new": "Wraps a moonwgpu device with an optional adapter label.",
    "WgpuBackend::execute": "Dispatches the kernel spec as compute pipelines on the wrapped GPU device.",
    "WgpuBackend::name": "Returns the backend name, `wgpu`.",
    # laws
    "tile_span_end": "Exclusive end offset of a tile span; contract proved by Z3.",
    "padded_size": "Padded axis length from before + inner + after; contract proved by Z3.",
    "stage_ring_slot": "Next slot index in a multi-buffered stage ring; contract proved by Z3.",
    "clamp_workgroup_size": "Clamps a requested workgroup size into `[1, max_wg]`; contract proved by Z3.",
}

METHOD_DOCS = {
    "TileKernelGenerator::generate": "Generator entry point used by moonast code generation.",
}

FIELD_DOCS = {
    "BufferDesc.name": "Buffer name used in generated bindings.",
    "BufferDesc.len": "Number of elements in the buffer.",
    "BufferDesc.read_only": "Whether the kernel only reads this buffer.",
    "ElemOp.Add": "Add two operands.",
    "ElemOp.Sub": "Subtract the second operand from the first.",
    "ElemOp.Mul": "Multiply two operands.",
    "ElemOp.Div": "Divide the first operand by the second.",
    "ElemOp.Relu": "Rectified linear unit, max(0, x).",
    "ElemOp.Scale": "Multiply by a constant scale factor.",
    "ElemOp.Fma": "Fused multiply-add with two constants.",
    "KernelSpec.name": "Kernel name.",
    "KernelSpec.tier": "Selected KernelTier.",
    "KernelSpec.op": "Tile-level operation.",
    "KernelSpec.inputs": "Input buffer descriptors.",
    "KernelSpec.outputs": "Output buffer descriptors.",
    "KernelSpec.workgroup": "Workgroup dimensions (x, y, z).",
    "KernelTier.Auto": "Portable block-level SPMD tier with a block shape.",
    "KernelTier.Staged": "Explicit storage pipeline with block shape, stage count, shared bytes, and optional swizzle.",
    "KernelTier.Raw": "Hand-written WGSL escape hatch with entry point and workgroup shape.",
    "MemorySpace.Global": "Global memory.",
    "MemorySpace.Shared": "On-chip shared memory.",
    "MemorySpace.Fragment": "Register fragment storage.",
    "ReduceKind.Sum": "Sum reduction.",
    "ReduceKind.Max": "Maximum reduction.",
    "ReduceKind.Min": "Minimum reduction.",
    "TileAttr.tier": "Tier name parsed from the attribute.",
    "TileAttr.block": "Tile block shape parsed from the attribute.",
    "TileAttr.stages": "Pipeline stage count parsed from the attribute.",
    "TileDType.F64": "64-bit floating point.",
    "TileDType.F32": "32-bit floating point.",
    "TileDType.F16": "16-bit floating point.",
    "TileDType.Bf16": "16-bit brain floating point.",
    "TileDType.F8E4M3": "8-bit float with 4 exponent and 3 mantissa bits.",
    "TileDType.F8E5M2": "8-bit float with 5 exponent and 2 mantissa bits.",
    "TileDType.Fp4E2M1": "4-bit float with 2 exponent and 1 mantissa bit.",
    "TileOp.Elementwise": "Elementwise map over contiguous elements.",
    "TileOp.Gemm": "Matrix multiply accumulate `(m, n, k)`.",
    "TileOp.RmsNorm": "Row-wise RMS normalization.",
    "TileOp.Conv2d": "2D convolution with kernel size, stride, and padding.",
    "TileOp.FlashAttn": "Tiled FlashAttention over sequence length and head dimension.",
    "TileBackend.name": "Short backend identifier.",
    "TileBackend.execute": "Executes a KernelSpec over flat double buffers.",
    "Refused.InvalidSpec": "The KernelSpec is malformed or unsupported.",
    "Refused.UnsupportedOp": "The requested tile operation is not supported by this backend.",
    "Refused.BackendFailure": "The backend failed while lowering or executing the kernel.",
    "Refused.OutOfBounds": "A shared-memory or buffer access left its valid range.",
    "Refused.RaceDetected": "Concurrent conflicting accesses were detected in simulation.",
    "Refused.BarrierDeadlock": "Threads reached barriers in an inconsistent order.",
    "PadMode.Zero": "Out-of-range coordinates read as zero and are marked invalid.",
    "PadMode.Clamp": "Out-of-range coordinates clamp to the nearest edge.",
    "PadMode.Reflect": "Out-of-range coordinates reflect back into the base range.",
    "PadMode.Mask": "Out-of-range coordinates are zeroed and marked invalid.",
    "Swizzle.bits": "Number of XOR bit lanes.",
    "Swizzle.base": "Bit offset of the swizzle window.",
    "Swizzle.shift": "Right shift applied before XOR.",
    "Layout.Mode": "Single mode with a size and a stride.",
    "Layout.Tuple": "Nested product of layouts.",
    "SymDim.Const": "Constant dimension.",
    "SymDim.Param": "Named symbolic parameter.",
    "SymDim.Add": "Sum of two symbolic dimensions.",
    "SymDim.Mul": "Product of two symbolic dimensions.",
    "SymDim.CeilDiv": "Ceiling division of two symbolic dimensions.",
    "SimConfig.check_races": "Enable data-race detection in SharedMem.",
    "SimConfig.check_bounds": "Enable shared-memory bounds checks.",
    "SimTrace.workgroups_run": "Number of workgroups executed.",
    "SimTrace.barriers_hit": "Number of barrier synchronisations reached.",
    "SimTrace.shared_reads": "Number of shared-memory reads recorded.",
    "SimTrace.shared_writes": "Number of shared-memory writes recorded.",
    "SimTrace.max_shared_used": "Peak number of shared-memory slots touched.",
    "CandidateTiming.name": "Candidate kernel name.",
    "CandidateTiming.workgroup": "Workgroup dimensions of the candidate.",
    "CandidateTiming.elapsed_ns": "Elapsed time in nanoseconds.",
    "CandidateTiming.used_timestamp_query": "Whether timing came from a GPU timestamp query.",
    "TuneResult.best_index": "Index of the fastest candidate.",
    "TuneResult.best_spec": "Winning KernelSpec.",
    "TuneResult.adapter_name": "Adapter label reported by the caller.",
    "TuneResult.timings": "Timings for every candidate.",
    "Refused.RankMismatch": "Coordinate rank differs from layout rank.",
    "Refused.IndexOutOfRange": "Coordinate index lies outside its mode size.",
    "Refused.NotDivisible": "A tile, window, or stride does not divide its axis.",
    "Refused.EmptyLayout": "A layout or shape is empty or has a non-positive size.",
    "Refused.UnknownParam": "A symbolic dimension names a parameter missing from the environment.",
    "Refused.SmtError": "The SMT solver returned an error while discharging a predicate.",
    "Refused.InvalidSpec": "The kernel specification is invalid.",
    "Refused.UnsupportedOp": "The requested tile operation is unsupported.",
    "Refused.BackendFailure": "The backend failed while emitting or executing a kernel.",
    "Refused.OutOfBounds": "A shared-memory access left its valid range.",
    "Refused.RaceDetected": "A data race was detected by the simulator.",
    "Refused.BarrierDeadlock": "A barrier deadlock was detected by the simulator.",
}


def esc(text):
    return html.escape(text, quote=False)


def md_inline(text):
    out = esc(text)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return out


def collect_source_docs(pkg_dir):
    docs = {}
    decl_re = re.compile(
        r"^pub(?:\([^)]*\))?\s+(?:fn(?:\[[^\]]*\])?\s+([A-Za-z0-9_:]+)|(?:struct|enum|suberror|trait)\s+([A-Za-z0-9_]+)|using\s+@\w+\s*\{\s*(?:type|trait)\s+([A-Za-z0-9_]+)|let\s+([A-Za-z0-9_]+))"
    )
    for path in sorted(pkg_dir.glob("*.mbt")):
        if path.name.endswith("_test.mbt") or path.name.endswith("_wbtest.mbt"):
            continue
        pending = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("///"):
                content = line[3:].strip()
                if content and content != "|":
                    pending.append(content)
                continue
            if not line:
                pending = []
                continue
            if line.startswith("#"):
                continue
            m = decl_re.match(line)
            if m and pending:
                name = next(g for g in m.groups() if g)
                if re.search(r"\bfn\b", line):
                    key = "fn:" + name
                elif re.search(r"\b(struct|enum|suberror)\b", line.split("{")[0]):
                    key = "type:" + name
                elif re.search(r"\btrait\b", line.split("{")[0]):
                    key = "trait:" + name
                else:
                    key = "let:" + name
                docs.setdefault(key, " ".join(pending))
            pending = []
    return docs


def parse_mbti(text, short):
    lines = text.splitlines()
    raw = []
    section = None
    i = 0
    derive = []
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("// "):
            section = line[3:].strip()
            i += 1
            continue
        if not line or line.startswith("// Generated") or line.startswith("package "):
            i += 1
            continue
        if line == "import {":
            depth = 1
            i += 1
            while i < len(lines) and depth > 0:
                depth += lines[i].count("{") - lines[i].count("}")
                i += 1
            continue
        if line.startswith("import") and "{" not in line:
            i += 1
            continue
        if line.startswith("#"):
            derive.append(line)
            i += 1
            continue
        if not line.startswith("pub"):
            i += 1
            continue
        block = [line]
        i += 1
        depth = line.count("{") - line.count("}")
        while depth > 0 and i < len(lines):
            b = lines[i].strip()
            block.append(b)
            depth += b.count("{") - b.count("}")
            i += 1
        raw.append({"block": block, "derive": derive[:], "section": section or ""})
        derive = []
    return raw


def parse_decl(item, short):
    block = item["block"]
    first = block[0]
    section = item["section"]
    m = re.match(r"pub using @(\w+)\s*\{\s*(type|trait)\s+([A-Za-z0-9_]+)\s*\}", first)
    if m:
        return {"kind": "re-export", "symbol": m.group(3), "owner": None, "alias": m.group(1),
                "member_kind": m.group(2), "signature": first, "fields": [], "methods": [],
                "section": section, "derive": item["derive"], "short": short}
    m = re.match(r"pub fn(?:\[([^\]]*)\])?\s+([A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)?)", first)
    if m:
        name = m.group(2)
        if "::" in name:
            owner = name.split("::", 1)[0]
            return {"kind": "method", "symbol": name, "owner": owner, "signature": first,
                    "fields": [], "methods": [], "section": section, "derive": item["derive"], "short": short}
        return {"kind": "function", "symbol": name, "owner": None, "signature": first,
                "fields": [], "methods": [], "section": section, "derive": item["derive"], "short": short}
    if re.match(r"pub(?:\([^)]*\))?\s+impl\b", first):
        m = re.search(r"impl\s+(.+?)\s+for\s+([A-Za-z0-9_]+)", first)
        return {"kind": "impl", "symbol": first, "owner": m.group(2) if m else None, "signature": first,
                "fields": [], "methods": [], "section": section, "derive": item["derive"], "short": short}
    m = re.match(r"pub(?:\([^)]*\))?\s+(struct|enum|suberror|trait)\s+([A-Za-z0-9_]+)", first)
    if m:
        kind = m.group(1)
        symbol = m.group(2)
        body = [b for b in block[1:] if b and b != "}"]
        if kind == "trait":
            return {"kind": kind, "symbol": symbol, "owner": None, "signature": first,
                    "fields": [], "methods": [b for b in body if b.startswith("fn ")] if body else [],
                    "section": section, "derive": item["derive"], "short": short}
        return {"kind": kind, "symbol": symbol, "owner": None, "signature": first,
                "fields": body, "methods": [], "section": section, "derive": item["derive"], "short": short}
    return {"kind": "item", "symbol": first, "owner": None, "signature": first,
            "fields": [], "methods": [], "section": section, "derive": item["derive"], "short": short}


def member_name(line):
    m = re.match(r"(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*(.*))?", line)
    return (m.group(1), (m.group(2) or "").strip()) if m else (line, "")


def describe(item, docs):
    if item["kind"] == "re-export":
        target = ALIAS.get(item["alias"], item["alias"])
        noun = "trait" if item["member_kind"] == "trait" else "type"
        return f"Root-facade re-export of {noun} `{item['symbol']}` from `{target}`."
    if item["kind"] == "impl":
        return f"Trait implementation attached to `{item.get('owner') or 'its type'}`."
    sym = item["symbol"]
    if item["kind"] in ("function", "method"):
        key = "fn:" + sym
        if key in docs and docs[key].strip():
            return docs[key].strip()
        if sym in FN_DOCS:
            return FN_DOCS[sym]
        if "::" in sym:
            owner, leaf = sym.split("::", 1)
            if sym in METHOD_DOCS:
                return METHOD_DOCS[sym]
            if f"{owner}::{leaf}" in FN_DOCS:
                return FN_DOCS[f"{owner}::{leaf}"]
        return f"Public function in package `moonbitstack/moontile/{item['short']}`."
    key = "type:" + sym
    if key in docs and docs[key].strip():
        return docs[key].strip()
    if sym in TYPE_DOCS:
        return TYPE_DOCS[sym]
    if item["kind"] == "trait":
        return f"Trait `{sym}`."
    return f"Public {item['kind']} `{sym}`."


def field_doc(type_name, line, kind):
    leaf, _ = member_name(line)
    full = f"{type_name}.{leaf}"
    if full in FIELD_DOCS:
        return FIELD_DOCS[full]
    if leaf in ("name", "len", "read_only", "tier", "block", "stages"):
        return f"{leaf} field of `{type_name}`."
    if re.match(r"^[A-Z][A-Za-z0-9_]*", line):
        return f"Variant `{leaf}` of `{type_name}`."
    return f"Field `{leaf}` of `{type_name}`."


def anchor_for(short, symbol):
    slug = re.sub(r"[^a-z0-9]+", "-", symbol.lower()).strip("-")
    return f"api-{short}-{slug}"


def render_item(item, docs):
    sym = item["symbol"]
    desc = describe(item, docs)
    anchor = anchor_for(item["short"], sym)
    kind_label = {"function": "fn", "method": "method", "struct": "struct", "enum": "enum",
                  "suberror": "error", "trait": "trait", "impl": "impl", "let": "let",
                  "type": "type", "re-export": "export", "item": "item"}.get(item["kind"], item["kind"])
    sig = item["signature"]
    search = (sym + " " + sig + " " + desc).lower()
    parts = [
        f'<article class="api-item api-item--{esc(item["kind"])}" id="{anchor}" data-search="{html.escape(search, quote=True)}">',
        '<div class="api-item__sig">',
        f'<span class="api-item__kind">{kind_label}</span>',
        f'<code>{esc(sig)}</code>',
        f'<a class="anchor" href="#{anchor}" aria-label="Link to {esc(sym)}">#</a>',
        "</div>",
        f'<p class="api-desc">{md_inline(desc)}</p>' if desc else "",
    ]
    if item["fields"]:
        parts.append('<ul class="api-fields">')
        for line in item["fields"]:
            parts.append(f'<li><code>{esc(line)}</code> &mdash; {md_inline(field_doc(sym, line, item["kind"]))}</li>')
        parts.append("</ul>")
    if item["methods"]:
        parts.append('<ul class="api-fields">')
        for line in item["methods"]:
            leaf = member_name(line)[0]
            d = f"Trait method `{leaf}` of `{sym}`."
            parts.append(f'<li><code>{esc(line)}</code> &mdash; {md_inline(d)}</li>')
        parts.append("</ul>")
    if item.get("derive"):
        parts.append(f'<p class="api-desc"><span class="api-item__kind">derive</span> {esc(" ".join(item["derive"]))}</p>')
    parts.append("</article>")
    return "\n".join(p for p in parts if p)


def render_package(pkg, items, docs):
    name, _, short, desc = pkg
    out = []
    out.append(f'<section class="api-pkg" id="pkg-{short}" data-pkg="{esc(name)}" data-search="{html.escape((name + " " + desc).lower(), quote=True)}">')
    out.append('<div class="api-pkg__head">')
    out.append(f'<span class="path">package {esc(name)}</span>')
    out.append(f"<h2>{esc(short)}</h2>")
    out.append(f"<p>{md_inline(desc)}</p>")
    out.append("</div>")
    reexports = [it for it in items if it["kind"] == "re-export"]
    funcs = [it for it in items if it["kind"] == "function"]
    errors = [it for it in items if it["kind"] == "suberror"]
    types = [it for it in items if it["kind"] in ("struct", "enum")]
    traits = [it for it in items if it["kind"] == "trait"]
    loose = [it for it in items if it["kind"] in ("method", "impl", "let", "type", "item")]
    type_map = {}
    for it in errors + types + traits:
        it["attached"] = []
        type_map[it["symbol"]] = it
    unattached = []
    for it in loose:
        owner = it.get("owner")
        if owner and owner in type_map:
            type_map[owner]["attached"].append(it)
        else:
            if it["kind"] in ("method", "impl") and it not in unattached:
                unattached.append(it)

    def group(label, entries, nested=False):
        if not entries:
            return
        out.append('<div class="api-group">')
        out.append(f'<div class="api-group__label">{label}</div>')
        for it in entries:
            out.append(render_item(it, docs))
            if it.get("attached"):
                for child in it["attached"]:
                    out.append(render_item(child, docs))
        out.append("</div>")

    if reexports:
        out.append('<div class="api-group">')
        out.append(f'<div class="api-group__label">Re-exports &middot; {len(reexports)} items</div>')
        out.append('<div class="reexport-grid">')
        for it in reexports:
            out.append(render_item(it, docs))
        out.append("</div></div>")
    group("Functions", funcs)
    group("Errors &amp; error types", errors)
    group("Types &amp; methods", types)
    group("Traits", traits)
    if unattached:
        group("Methods &amp; implementations", unattached)
    out.append("</section>")
    return "\n".join(out)


def page_head(title, desc, active, version):
    return f"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(desc)}">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 96 96'%3E%3Cg fill='%230e1113'%3E%3Crect x='16' y='16' width='53.5' height='8'/%3E%3Crect x='72' y='16' width='8' height='53.5'/%3E%3Crect x='26.5' y='72' width='53.5' height='8'/%3E%3Crect x='16' y='26.5' width='8' height='53.5'/%3E%3Crect x='32' y='8' width='8' height='10'/%3E%3Crect x='56' y='8' width='8' height='10'/%3E%3Crect x='32' y='78' width='8' height='10'/%3E%3Crect x='56' y='78' width='8' height='10'/%3E%3Crect x='8' y='32' width='10' height='8'/%3E%3Crect x='8' y='56' width='10' height='8'/%3E%3Crect x='78' y='32' width='10' height='8'/%3E%3Crect x='78' y='56' width='10' height='8'/%3E%3Crect x='36' y='36' width='24' height='24'/%3E%3C/g%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..900&family=IBM+Plex+Mono:ital,wght@0,400;0,500;0,600;1,400&family=Pixelify+Sans:wght@400..700&family=Archivo+Black&family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/theme.css">
<script src="assets/site.js" defer></script>
<script src="assets/api.js" defer></script>
</head>
<body>
<a class="skip" href="#api-main" data-zh="跳到参考">Skip to the reference</a>
<header class="site-head">
  <div class="wrap head-in">
    <a class="brand" href="./index.html" aria-label="moontile overview">
      <svg viewBox="0 0 96 96" width="30" height="30" aria-hidden="true" focusable="false" fill="currentColor"><rect x="16" y="16" width="53.5" height="8"/><rect x="72" y="16" width="8" height="53.5"/><rect x="26.5" y="72" width="53.5" height="8"/><rect x="16" y="26.5" width="8" height="53.5"/><rect x="32" y="8" width="8" height="10"/><rect x="56" y="8" width="8" height="10"/><rect x="32" y="78" width="8" height="10"/><rect x="56" y="78" width="8" height="10"/><rect x="8" y="32" width="10" height="8"/><rect x="8" y="56" width="10" height="8"/><rect x="78" y="32" width="10" height="8"/><rect x="78" y="56" width="10" height="8"/><rect x="36" y="36" width="24" height="24"/></svg>
      <span class="brand-word">moontile</span>
      <span class="brand-tag" data-zh="瓦片布局编译器">tile layout compiler</span>
    </a>
    <nav class="mainnav" aria-label="Primary">
      <a href="./index.html" data-zh="概览">Overview</a>
      <a href="./guide.html" data-zh="指南">Guide</a>
      <a href="./api.html" aria-current="page" data-zh="参考">Reference</a>
      <a href="./lab.html" data-zh="工坊">Studio</a>
    </nav>
    <div class="tools">
      <div class="langtoggle" role="group" aria-label="Language">
        <button type="button" data-lang-set="en">EN</button>
        <button type="button" data-lang-set="zh">中</button>
      </div>
      <div class="menu">
        <button class="toolbtn" id="theme-button" type="button" aria-haspopup="true" aria-expanded="false" aria-controls="theme-panel">
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><circle cx="10" cy="10" r="6.5"/><path d="M10 1.5v2M10 16.5v2M1.5 10h2M16.5 10h2M4 4l1.4 1.4M14.6 14.6L16 16M16 4l-1.4 1.4M5.4 14.6L4 16"/></svg>
          <span class="toolbtn__label" data-zh="跟随系统">Follow system</span>
        </button>
        <div class="popover" id="theme-panel" hidden>
          <div class="popover__head"><span data-zh="纸面">Paper</span><small data-zh="主题与定时">Theme &amp; schedule</small></div>
          <div class="theme-grid" role="radiogroup" aria-label="Theme">
            <button class="opt" type="button" role="radio" aria-checked="true" data-theme-opt="system"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><rect x="2.5" y="3.5" width="15" height="10" rx="1"/><path d="M7 16.5h6M10 13.5v3"/></svg><span><span data-zh="跟随系统">Follow system</span><small data-zh="匹配系统明暗">Match OS preference</small></span></button>
            <button class="opt" type="button" role="radio" aria-checked="false" data-theme-opt="light"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><circle cx="10" cy="10" r="3.4"/><path d="M10 2.2v1.8M10 16v1.8M2.2 10H4M16 10h1.8M4.5 4.5l1.3 1.3M14.2 14.2l1.3 1.3M15.5 4.5l-1.3 1.3M5.8 14.2l-1.3 1.3"/></svg><span><span data-zh="日间纸本">Light paper</span><small data-zh="微冷中性纸面">Cool-neutral stock</small></span></button>
            <button class="opt" type="button" role="radio" aria-checked="false" data-theme-opt="dark"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><path d="M16.2 12.2A7.2 7.2 0 0 1 7.8 3.8a7.4 7.4 0 1 0 8.4 8.4z"/></svg><span><span data-zh="夜间纸本">Dark paper</span><small data-zh="石墨纸面">Graphite stock</small></span></button>
            <button class="opt" type="button" role="radio" aria-checked="false" data-theme-opt="scheduled"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="M10 5.5V10l3 2"/></svg><span><span data-zh="定时">Scheduled</span><small data-zh="07:00–19:00 日间">07:00–19:00 light</small></span></button>
          </div>
          <div class="tzblock">
            <label for="tz-input"><span data-zh="时区">Time zone</span><span data-zh="用于定时主题">for scheduled theme</span></label>
            <div class="tzcombo"><input id="tz-input" type="text" autocomplete="off" spellcheck="false" aria-label="IANA time zone" aria-controls="tz-list"></div>
            <ul class="tzlist" id="tz-list" role="listbox" aria-label="IANA time zones"></ul>
          </div>
        </div>
      </div>
      <a class="repo-link" href="https://github.com/moonbitstack/moontile" target="_blank" rel="noopener">
        <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 .2a8 8 0 0 0-2.5 15.6c.4.1.5-.2.5-.4v-1.5c-2.2.5-2.7-1-2.7-1-.4-.9-.9-1.1-.9-1.1-.7-.5.1-.5.1-.5.8.1 1.2.8 1.2.8.7 1.2 1.9.9 2.3.7.1-.5.3-.9.5-1.1-1.8-.2-3.6-.9-3.6-4a3.1 3.1 0 0 1 .8-2.1c-.1-.2-.4-1 .1-2.1 0 0 .7-.2 2.2.8a7.6 7.6 0 0 1 4 0c1.5-1 2.2-.8 2.2-.8.4 1.1.2 1.9.1 2.1.5.6.8 1.3.8 2.1 0 3.1-1.9 3.8-3.6 4 .3.3.6.8.6 1.6v2.3c0 .2.1.5.5.4A8 8 0 0 0 8 .2z"/></svg>
        <span>GitHub</span>
      </a>
    </div>
  </div>
</header>
<main id="api-main">
  <section class="pagehead pagehead--compact">
    <div class="wrap">
      <div class="kicker"><i></i><span data-zh="完整 API 参考 · 自动生成的索引">Complete reference &middot; generated index</span></div>
      <h1 class="display" data-zh="每个公开名字，<span class='thin'>都在册。</span>">Every public name, <span class="thin">on record.</span></h1>
      <p class="standfirst" data-zh="由各包生成的 pkg.generated.mbti 与源码文档注释自动排印，覆盖全部公开类型、函数、方法、字段、变体、trait 实现与重导出。">Generated from each package&rsquo;s <code>pkg.generated.mbti</code> and source documentation, covering every public type, function, method, field, variant, trait implementation, and re-export.</p>
    </div>
  </section>
  <div class="wrap api-layout">
    <aside class="api-side" aria-label="Packages">
      <h2 data-zh="包索引">Package index</h2>
      <ol>
"""


def page_tail(version):
    return f"""      </ol>
    </aside>
    <div class="api-main" id="api-groups">
      <div class="api-tools">
        <label class="api-search" for="api-search">
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.2"/><path d="M12.5 12.5L17 17"/></svg>
          <input id="api-search" type="search" placeholder="Filter symbols, signatures, descriptions…" data-zh-placeholder="筛选符号、签名或描述…" autocomplete="off" spellcheck="false" aria-label="Filter API entries">
        </label>
        <span class="api-count" id="api-count">{{count}}</span>
      </div>
      <p class="api-intro" data-zh="接口按包分节：先列函数，再列错误与类型（方法紧随所属类型），最后是 trait、方法与实现。每条声明都带稳定锚点，便于在文章或 issue 中引用。">Entries are grouped by package: standalone functions first, then errors and types with their methods nested under the owning type, followed by traits, methods, and implementations. Every declaration carries a stable anchor for citing from articles or issue threads.</p>
      <div class="api-empty" id="api-empty" data-zh="没有与当前筛选匹配的声明。按 Esc 清空检索。">No declaration matches this filter. Press Esc to clear the search.</div>
__PACKAGES__
      <p class="api-desc" style="margin-top:16px">Generated by <code>scripts/gen_api.py</code> from <code>pkg.generated.mbti</code> and <code>///</code> source comments.</p>
    </div>
  </div>
</main>
<footer class="colophon">
  <div class="wrap">
    <div class="foot-row">
      <span class="foot-brand"><svg viewBox="0 0 96 96" width="22" height="22" aria-hidden="true" focusable="false" fill="currentColor"><rect x="16" y="16" width="53.5" height="8"/><rect x="72" y="16" width="8" height="53.5"/><rect x="26.5" y="72" width="53.5" height="8"/><rect x="16" y="26.5" width="8" height="53.5"/><rect x="32" y="8" width="8" height="10"/><rect x="56" y="8" width="8" height="10"/><rect x="32" y="78" width="8" height="10"/><rect x="56" y="78" width="8" height="10"/><rect x="8" y="32" width="10" height="8"/><rect x="8" y="56" width="10" height="8"/><rect x="78" y="32" width="10" height="8"/><rect x="78" y="56" width="10" height="8"/><rect x="36" y="36" width="24" height="24"/></svg><span>moontile</span></span>
      <span data-zh="完整 API 参考">Complete API reference</span>
      <span><a href="https://github.com/moonbitstack/moontile" target="_blank" rel="noopener">github.com/moonbitstack/moontile ↗</a></span>
    </div>
    <div class="skin-note" data-zh="稀有版本会在首次访问时随机出现：微暖纸 5% · 黑白织纹 7% · 像素 5% · 新造型 5%，同一会话保持不变。">Rare editions roll once per session: warm stock 5% · grayscale weave 7% · pixel 5% · neoplastic 5%.</div>
    <div class="foot-base">
      <span>moontile <!--gen:version-->{version}<!--/gen--> · {{pkg_count}} packages · Apache-2.0</span>
      <span><a href="./index.html" data-zh="概览">Overview</a> · <a href="./guide.html" data-zh="指南">Guide</a> · <a href="./api.html" data-zh="参考">Reference</a> · <a href="./lab.html" data-zh="工坊">Studio</a> · <a href="https://mooncakes.io/docs/moonbitstack/moontile" target="_blank" rel="noopener">mooncakes.io ↗</a></span>
    </div>
  </div>
</footer>
</body>
</html>
"""


def fill_markers(values):
    pattern = re.compile(r"(<!--gen:([a-z0-9_-]+)-->)(.*?)(<!--/gen-->)", re.S)
    changed = []
    for name in ("index.html", "guide.html", "lab.html"):
        path = DOCS / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")

        def repl(m):
            key = m.group(2)
            if key in values:
                return f"{m.group(1)}{values[key]}{m.group(4)}"
            return m.group(0)

        new = pattern.sub(repl, text)
        if new != text:
            path.write_text(new, encoding="utf-8", newline="\n")
            changed.append(path)
    return changed


def main():
    mod_text = (ROOT / "moon.mod").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', mod_text, re.M).group(1)
    parsed = []
    total_items = 0
    sidebar = []
    for name, directory, short, desc in PACKAGES:
        mbti_path = directory / "pkg.generated.mbti"
        if not mbti_path.exists():
            print(f"missing {mbti_path}", file=sys.stderr)
            return 1
        text = mbti_path.read_text(encoding="utf-8")
        raw = parse_mbti(text, short)
        items = [parse_decl(r, short) for r in raw]
        docs = collect_source_docs(directory)
        total_items += len(items)
        parsed.append((name, short, desc, items, docs))
        label = "moontile (root)" if short == "moontile" else f"moontile/{short}"
        sidebar.append(f'        <li><a href="#pkg-{short}" data-pkg-link="{short}">{esc(label)}<small>{esc(desc)}</small></a></li>')

    blocks = []
    for name, short, desc, items, docs in parsed:
        blocks.append(render_package((name, None, short, desc), items, docs))

    html_text = page_head(f"Reference — moontile", "Complete API reference for moontile: layout algebra, arrangement, kernel compiler, simulator, CPU and GPU backends, and proved laws.", "api", version)
    html_text += "\n".join(sidebar)
    html_text += page_tail(version)
    html_text = html_text.replace("__PACKAGES__", "\n".join(blocks))
    html_text = html_text.replace("{count}", f"All {total_items} entries")
    html_text = html_text.replace("{pkg_count}", str(len(PACKAGES)))
    (DOCS / "api.html").write_text(html_text, encoding="utf-8", newline="\n")

    values = {
        "version": version,
        "packages": str(len(PACKAGES)),
        "packages00": f"{len(PACKAGES):02d}",
        "api_items": str(total_items),
    }
    changed = fill_markers(values)
    print(f"wrote docs/api.html ({total_items} public declarations, {len(PACKAGES)} packages)")
    for path in changed:
        print(f"updated {path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
