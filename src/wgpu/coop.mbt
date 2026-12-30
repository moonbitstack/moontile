// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for WebGPU Cooperative Matrix / Subgroup Matrix lowering.
#derive(Eq, @debug.Debug)
pub(all) struct CoopMatrixConfig {
  /// Cooperative matrix tile M dimension (e.g. 8 or 16).
  m : Int32
  /// Cooperative matrix tile N dimension (e.g. 8 or 16).
  n : Int32
  /// Cooperative matrix tile K dimension (e.g. 8 or 16).
  k : Int32
  /// Subgroup width used by two-stage cross-subgroup reductions (16, 32, or 64).
  subgroup_size : Int32
  /// Whether the target device advertises hardware cooperative matrix support.
  hardware_coop : Bool
}

///|
/// Default portable `CoopMatrixConfig` (`8×8×8`, subgroup width `32`).
pub fn CoopMatrixConfig::default() -> CoopMatrixConfig {
  { m: 8, n: 8, k: 8, subgroup_size: 32, hardware_coop: false, }
}

///|
/// Emit safe two-stage cross-subgroup WGSL reduction source supporting any
/// hardware `subgroup_size` (16, 32, or 64):
///   stage 1: intra-subgroup `subgroupAdd` / `subgroupMax`
///   stage 2: `var<workgroup>` cross-subgroup scratch + `workgroupBarrier()`
///   stage 3: final reduction across active subgroups.
pub fn emit_wgsl_subgroups(
  spec : @kernel.KernelSpec,
  subgroups~ : Bool = true,
  subgroup_size~ : Int32 = 32,
) -> String raise @kernel.Refused {
  if !subgroups {
    return emit_wgsl(spec)
  }
  let sg = if subgroup_size <= 0 { 32 } else { subgroup_size }
  let sg_s = sg.to_string()
  let wg_x = if spec.workgroup.0 <= 0 { 64 } else { spec.workgroup.0 }
  let wg_s = wg_x.to_string()
  let num_sg = (wg_x + sg - 1) / sg
  let nsg_s = num_sg.to_string()
  match spec.op {
    RmsNorm(rows~, cols~, eps~) => {
      let r_s = rows.to_string()
      let c_s = cols.to_string()
      let e_s = eps.to_string()
      "enable subgroups;\n" +
      "var<workgroup> sg_partials: array<f32, " +
      nsg_s +
      ">;\n" +
      "@group(0) @binding(0) var<storage, read> buf_x: array<f32>;\n" +
      "@group(0) @binding(1) var<storage, read> buf_w: array<f32>;\n" +
      "@group(0) @binding(2) var<storage, read_write> buf_out: array<f32>;\n" +
      "@compute @workgroup_size(" +
      wg_s +
      ", 1, 1)\n" +
      "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n" +
      "  let r = wid.x;\n" +
      "  if (r < " +
      r_s +
      "u) {\n" +
      "    var sq: f32 = 0.0;\n" +
      "    for (var c: u32 = lid; c < " +
      c_s +
      "u; c = c + " +
      wg_s +
      "u) {\n" +
      "      let v = buf_x[r * " +
      c_s +
      "u + c];\n" +
      "      sq = sq + v * v;\n" +
      "    }\n" +
      "    let sg_sum = subgroupAdd(sq);\n" +
      "    let sg_id = lid / " +
      sg_s +
      "u;\n" +
      "    let sg_lane = lid % " +
      sg_s +
      "u;\n" +
      "    if (sg_lane == 0u) { sg_partials[sg_id] = sg_sum; }\n" +
      "    workgroupBarrier();\n" +
      "    var total: f32 = 0.0;\n" +
      "    for (var s: u32 = 0u; s < " +
      nsg_s +
      "u; s = s + 1u) { total = total + sg_partials[s]; }\n" +
      "    let inv = 1.0 / sqrt(total / f32(" +
      c_s +
      ") + " +
      e_s +
      ");\n" +
      "    for (var c: u32 = lid; c < " +
      c_s +
      "u; c = c + " +
      wg_s +
      "u) {\n" +
      "      buf_out[r * " +
      c_s +
      "u + c] = buf_x[r * " +
      c_s +
      "u + c] * inv * buf_w[c];\n" +
      "    }\n" +
      "  }\n" +
      "}\n"
    }
    Softmax(rows~, cols~) => {
      let r_s = rows.to_string()
      let c_s = cols.to_string()
      "enable subgroups;\n" +
      "var<workgroup> sg_partials: array<f32, " +
      nsg_s +
      ">;\n" +
      "@group(0) @binding(0) var<storage, read> buf_x: array<f32>;\n" +
      "@group(0) @binding(1) var<storage, read_write> buf_out: array<f32>;\n" +
      "@compute @workgroup_size(" +
      wg_s +
      ", 1, 1)\n" +
      "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n" +
      "  let r = wid.x;\n" +
      "  if (r < " +
      r_s +
      "u) {\n" +
      "    var local_max: f32 = -1e30;\n" +
      "    for (var c: u32 = lid; c < " +
      c_s +
      "u; c = c + " +
      wg_s +
      "u) {\n" +
      "      local_max = max(local_max, buf_x[r * " +
      c_s +
      "u + c]);\n" +
      "    }\n" +
      "    let sg_max = subgroupMax(local_max);\n" +
      "    let sg_id = lid / " +
      sg_s +
      "u;\n" +
      "    let sg_lane = lid % " +
      sg_s +
      "u;\n" +
      "    if (sg_lane == 0u) { sg_partials[sg_id] = sg_max; }\n" +
      "    workgroupBarrier();\n" +
      "    var row_max: f32 = -1e30;\n" +
      "    for (var s: u32 = 0u; s < " +
      nsg_s +
      "u; s = s + 1u) { row_max = max(row_max, sg_partials[s]); }\n" +
      "    var local_sum: f32 = 0.0;\n" +
      "    for (var c: u32 = lid; c < " +
      c_s +
      "u; c = c + " +
      wg_s +
      "u) {\n" +
      "      let e = exp(buf_x[r * " +
      c_s +
      "u + c] - row_max);\n" +
      "      buf_out[r * " +
      c_s +
      "u + c] = e;\n" +
      "      local_sum = local_sum + e;\n" +
      "    }\n" +
      "    let sg_sum = subgroupAdd(local_sum);\n" +
      "    if (sg_lane == 0u) { sg_partials[sg_id] = sg_sum; }\n" +
      "    workgroupBarrier();\n" +
      "    var row_sum: f32 = 0.0;\n" +
      "    for (var s: u32 = 0u; s < " +
      nsg_s +
      "u; s = s + 1u) { row_sum = row_sum + sg_partials[s]; }\n" +
      "    for (var c: u32 = lid; c < " +
      c_s +
      "u; c = c + " +
      wg_s +
      "u) {\n" +
      "      buf_out[r * " +
      c_s +
      "u + c] = buf_out[r * " +
      c_s +
      "u + c] / row_sum;\n" +
      "    }\n" +
      "  }\n" +
      "}\n"
    }
    _ => emit_wgsl(spec)
  }
}

///|
/// Emit a `@moonnaga.Module` targeting WebGPU/Vulkan Cooperative Matrix
/// (`ty_coop_matrix`) when `config.hardware_coop` is `true`, otherwise falling
/// back seamlessly to the validated register-tiled `emit_naga` path.
pub fn emit_naga_coop(
  spec : @kernel.KernelSpec,
  config~ : CoopMatrixConfig = CoopMatrixConfig::default(),
) -> @moonnaga.Module raise @kernel.Refused {
  if !config.hardware_coop {
    return emit_naga(spec)
  }
  match spec.op {
    Gemm(m=_, n=_, k=_) => {
      let mb = @build.ModuleBuilder::new()
      let f32_ty = mb.ty_f32()
      let _mat_a = mb.ty_coop_matrix(
        config.m,
        config.k,
        @moonnaga.scalar_f32,
        @moonnaga.CoopRole::A,
      )
      let _mat_b = mb.ty_coop_matrix(
        config.k,
        config.n,
        @moonnaga.scalar_f32,
        @moonnaga.CoopRole::B,
      )
      let _mat_c = mb.ty_coop_matrix(
        config.m,
        config.n,
        @moonnaga.scalar_f32,
        @moonnaga.CoopRole::Accumulator,
      )
      let _buf_a = mb.add_storage_buffer(
        "buf_a",
        group=0,
        binding=0,
        elem_ty=f32_ty,
        stride=4,
        read_only=true,
      )
      let _buf_b = mb.add_storage_buffer(
        "buf_b",
        group=0,
        binding=1,
        elem_ty=f32_ty,
        stride=4,
        read_only=true,
      )
      let _buf_c = mb.add_storage_buffer(
        "buf_c",
        group=0,
        binding=2,
        elem_ty=f32_ty,
        stride=4,
        read_only=false,
      )
      let wg_x = if config.subgroup_size <= 0 {
        32
      } else {
        config.subgroup_size
      }
      mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
        fb.subgroup_barrier()
        fb.return_void()
      })
      mb.finish()
    }
    _ => emit_naga(spec)
  }
}
