// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn parse_wgsl_module(source : String) -> @moonnaga.Module raise @kernel.Refused {
  match @compile.parse(source) {
    Ok(m) => m
    Err(err) =>
      raise @kernel.Refused::BackendFailure("WGSL parse error: " + err.message)
  }
}

///|
fn build_elementwise_module(
  op : @kernel.ElemOp,
  len : Int32,
  wg_x : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_a = mb.add_storage_buffer(
    "buf_a",
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let has_b = match op {
    Add | Sub | Mul | Div => true
    Relu | Scale(_) | Fma(_, _) => false
  }
  let buf_b = if has_b {
    Some(
      mb.add_storage_buffer(
        "buf_b",
        group=0,
        binding=1,
        elem_ty=f32_ty,
        stride=4,
        read_only=true,
      ),
    )
  } else {
    None
  }
  let out_binding = if has_b { 2 } else { 1 }
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=out_binding,
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let idx = fb.access_index(gid, 0)
    let bound = fb.const_u32(len.reinterpret_as_uint())
    let cond = fb.binary(@moonnaga.Less, idx, bound)
    fb.if_then(cond, fn(b) {
      let av = b.load(b.access(b.global_ptr(buf_a), idx))
      let res = match (op, buf_b) {
        (Add, Some(bb)) => {
          let bv = b.load(b.access(b.global_ptr(bb), idx))
          b.binary(@moonnaga.Add, av, bv)
        }
        (Sub, Some(bb)) => {
          let bv = b.load(b.access(b.global_ptr(bb), idx))
          b.binary(@moonnaga.Subtract, av, bv)
        }
        (Mul, Some(bb)) => {
          let bv = b.load(b.access(b.global_ptr(bb), idx))
          b.binary(@moonnaga.Multiply, av, bv)
        }
        (Div, Some(bb)) => {
          let bv = b.load(b.access(b.global_ptr(bb), idx))
          b.binary(@moonnaga.Divide, av, bv)
        }
        (Relu, _) => b.math(@moonnaga.Max, av, arg1=b.const_f32(0.0F))
        (Scale(s), _) =>
          b.binary(@moonnaga.Multiply, av, b.const_f32(Float::from_double(s)))
        (Fma(s, bias), _) => {
          let scaled = b.binary(
            @moonnaga.Multiply,
            av,
            b.const_f32(Float::from_double(s)),
          )
          b.binary(@moonnaga.Add, scaled, b.const_f32(Float::from_double(bias)))
        }
        _ => av
      }
      b.store(b.access(b.global_ptr(buf_out), idx), res)
    })
    fb.return_void()
  })
  mb.finish()
}

///|
fn build_gemm_module(
  m : Int32,
  n : Int32,
  k : Int32,
  wg_x : Int32,
  wg_y : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_a = mb.add_storage_buffer(
    "buf_a",
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_b = mb.add_storage_buffer(
    "buf_b",
    group=0,
    binding=1,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_c = mb.add_storage_buffer(
    "buf_c",
    group=0,
    binding=2,
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  mb.add_compute_entry("main", (wg_x, wg_y, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let col = fb.access_index(gid, 0)
    let row = fb.access_index(gid, 1)
    let m_u = fb.const_u32(m.reinterpret_as_uint())
    let n_u = fb.const_u32(n.reinterpret_as_uint())
    let k_u = fb.const_u32(k.reinterpret_as_uint())
    let cond_r = fb.binary(@moonnaga.Less, row, m_u)
    let cond_c = fb.binary(@moonnaga.Less, col, n_u)
    let cond = fb.binary(@moonnaga.LogicalAnd, cond_r, cond_c)
    fb.if_then(cond, fn(b) {
      let acc = b.local_var("acc", f32_ty, init=b.const_f32(0.0F))
      let row_off = b.binary(@moonnaga.Multiply, row, k_u)
      for kk in 0..<k {
        let ku = b.const_u32(kk.reinterpret_as_uint())
        let a_idx = b.binary(@moonnaga.Add, row_off, ku)
        let b_row = b.binary(@moonnaga.Multiply, ku, n_u)
        let b_idx = b.binary(@moonnaga.Add, b_row, col)
        let av = b.load(b.access(b.global_ptr(buf_a), a_idx))
        let bv = b.load(b.access(b.global_ptr(buf_b), b_idx))
        let prod = b.binary(@moonnaga.Multiply, av, bv)
        let cur = b.load(acc)
        b.store(acc, b.binary(@moonnaga.Add, cur, prod))
      }
      let c_idx = b.binary(
        @moonnaga.Add,
        b.binary(@moonnaga.Multiply, row, n_u),
        col,
      )
      b.store(b.access(b.global_ptr(buf_c), c_idx), b.load(acc))
    })
    fb.return_void()
  })
  mb.finish()
}

///|
/// Build a validated `@moonnaga.Module` for `spec` using typed `@moonnaga/build`
/// IR construction (or WGSL parsing for `Raw` kernels).
pub fn emit_naga(
  spec : @kernel.KernelSpec,
) -> @moonnaga.Module raise @kernel.Refused {
  match spec.tier {
    Raw(wgsl~, entry=_, workgroup=_) => return parse_wgsl_module(wgsl)
    _ => ()
  }
  let wg_x = if spec.workgroup.0 <= 0 { 1 } else { spec.workgroup.0 }
  let wg_y = if spec.workgroup.1 <= 0 { 1 } else { spec.workgroup.1 }
  match spec.op {
    Elementwise(op) => build_elementwise_module(op, spec.outputs[0].len, wg_x)
    Gemm(m~, n~, k~) =>
      if k <= 32 {
        build_gemm_module(m, n, k, wg_x, wg_y)
      } else {
        let m_s = m.to_string()
        let n_s = n.to_string()
        let k_s = k.to_string()
        let src = "@group(0) @binding(0) var<storage, read> buf_a: array<f32>;\n" +
          "@group(0) @binding(1) var<storage, read> buf_b: array<f32>;\n" +
          "@group(0) @binding(2) var<storage, read_write> buf_c: array<f32>;\n" +
          "@compute @workgroup_size(16, 16, 1)\n" +
          "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
          "  let col = gid.x;\n" +
          "  let row = gid.y;\n" +
          "  if (row < " +
          m_s +
          "u && col < " +
          n_s +
          "u) {\n" +
          "    var acc: f32 = 0.0;\n" +
          "    for (var kk: u32 = 0u; kk < " +
          k_s +
          "u; kk = kk + 1u) {\n" +
          "      acc = acc + buf_a[row * " +
          k_s +
          "u + kk] * buf_b[kk * " +
          n_s +
          "u + col];\n" +
          "    }\n" +
          "    buf_c[row * " +
          n_s +
          "u + col] = acc;\n" +
          "  }\n" +
          "}\n"
        parse_wgsl_module(src)
      }
    RmsNorm(rows~, cols~, eps~) => {
      let r_s = rows.to_string()
      let c_s = cols.to_string()
      let e_s = eps.to_string()
      let src = "@group(0) @binding(0) var<storage, read> buf_x: array<f32>;\n" +
        "@group(0) @binding(1) var<storage, read> buf_w: array<f32>;\n" +
        "@group(0) @binding(2) var<storage, read_write> buf_out: array<f32>;\n" +
        "@compute @workgroup_size(64, 1, 1)\n" +
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
        "  let r = gid.x;\n" +
        "  if (r < " +
        r_s +
        "u) {\n" +
        "    var sq: f32 = 0.0;\n" +
        "    for (var c: u32 = 0u; c < " +
        c_s +
        "u; c = c + 1u) {\n" +
        "      let v = buf_x[r * " +
        c_s +
        "u + c];\n" +
        "      sq = sq + v * v;\n" +
        "    }\n" +
        "    let inv = 1.0 / sqrt(sq / f32(" +
        c_s +
        ") + " +
        e_s +
        ");\n" +
        "    for (var c: u32 = 0u; c < " +
        c_s +
        "u; c = c + 1u) {\n" +
        "      buf_out[r * " +
        c_s +
        "u + c] = buf_x[r * " +
        c_s +
        "u + c] * inv * buf_w[c];\n" +
        "    }\n" +
        "  }\n" +
        "}\n"
      parse_wgsl_module(src)
    }
    _ =>
      raise @kernel.Refused::UnsupportedOp(
        "WGSL emission for this op is not enabled yet",
      )
  }
}

///|
/// Validate and emit WGSL source for `spec` via `@moonnaga`.
pub fn emit_wgsl(spec : @kernel.KernelSpec) -> String raise @kernel.Refused {
  match spec.tier {
    Raw(wgsl~, entry=_, workgroup=_) => return wgsl
    _ => ()
  }
  let shader = emit_naga(spec)
  let info = match
    @valid.validate(shader, capabilities=@valid.capabilities_all) {
    Ok(info) => info
    Err(err) =>
      raise @kernel.Refused::BackendFailure(
        "naga validate failed: " + err.message,
      )
  }
  ignore(info)
  @wgsl.write_module(shader)
}

///|
/// Validate and emit Vulkan-compatible SPIR-V binary for `spec` via `@moonnaga`.
pub fn emit_spirv(spec : @kernel.KernelSpec) -> Bytes raise @kernel.Refused {
  let shader = emit_naga(spec)
  let info = match
    @valid.validate(shader, capabilities=@valid.capabilities_all) {
    Ok(info) => info
    Err(err) =>
      raise @kernel.Refused::BackendFailure(
        "naga validate failed: " + err.message,
      )
  }
  let reg = @compile.BackendRegistry::standard()
  reg.compile("spirv", shader, info) catch {
    @compile.Failed(msg) =>
      raise @kernel.Refused::BackendFailure("naga spirv failed: " + msg)
  }
}
