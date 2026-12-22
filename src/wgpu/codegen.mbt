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
      let mut acc = b.const_f32(0.0F)
      let row_off = b.binary(@moonnaga.Multiply, row, k_u)
      for kk in 0..<k {
        let ku = b.const_u32(kk.reinterpret_as_uint())
        let a_idx = b.binary(@moonnaga.Add, row_off, ku)
        let b_row = b.binary(@moonnaga.Multiply, ku, n_u)
        let b_idx = b.binary(@moonnaga.Add, b_row, col)
        let av = b.load(b.access(b.global_ptr(buf_a), a_idx))
        let bv = b.load(b.access(b.global_ptr(buf_b), b_idx))
        let prod = b.binary(@moonnaga.Multiply, av, bv)
        acc = b.binary(@moonnaga.Add, acc, prod)
      }
      let c_idx = b.binary(
        @moonnaga.Add,
        b.binary(@moonnaga.Multiply, row, n_u),
        col,
      )
      b.store(b.access(b.global_ptr(buf_c), c_idx), acc)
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
    Softmax(rows~, cols~) => {
      let r_s = rows.to_string()
      let c_s = cols.to_string()
      let src = "@group(0) @binding(0) var<storage, read> buf_x: array<f32>;\n" +
        "@group(0) @binding(1) var<storage, read_write> buf_out: array<f32>;\n" +
        "@compute @workgroup_size(64, 1, 1)\n" +
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
        "  let r = gid.x;\n" +
        "  if (r < " +
        r_s +
        "u) {\n" +
        "    var m: f32 = buf_x[r * " +
        c_s +
        "u];\n" +
        "    var c1: u32 = 1u;\n" +
        "    while (c1 < " +
        c_s +
        "u) {\n" +
        "      m = max(m, buf_x[r * " +
        c_s +
        "u + c1]);\n" +
        "      c1 = c1 + 1u;\n" +
        "    }\n" +
        "    var sum: f32 = 0.0;\n" +
        "    var c2: u32 = 0u;\n" +
        "    while (c2 < " +
        c_s +
        "u) {\n" +
        "      let e = exp(buf_x[r * " +
        c_s +
        "u + c2] - m);\n" +
        "      buf_out[r * " +
        c_s +
        "u + c2] = e;\n" +
        "      sum = sum + e;\n" +
        "      c2 = c2 + 1u;\n" +
        "    }\n" +
        "    var c3: u32 = 0u;\n" +
        "    while (c3 < " +
        c_s +
        "u) {\n" +
        "      buf_out[r * " +
        c_s +
        "u + c3] = buf_out[r * " +
        c_s +
        "u + c3] / sum;\n" +
        "      c3 = c3 + 1u;\n" +
        "    }\n" +
        "  }\n" +
        "}\n"
      parse_wgsl_module(src)
    }
    Rope(seq_len~, head_dim~, theta~) => {
      let s_s = seq_len.to_string()
      let d_s = head_dim.to_string()
      let half_s = (head_dim / 2).to_string()
      let th_s = theta.to_string()
      let src = "@group(0) @binding(0) var<storage, read> buf_x: array<f32>;\n" +
        "@group(0) @binding(1) var<storage, read_write> buf_out: array<f32>;\n" +
        "@compute @workgroup_size(16, 1, 1)\n" +
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
        "  let pos = gid.x;\n" +
        "  if (pos < " +
        s_s +
        "u) {\n" +
        "    let base = pos * " +
        d_s +
        "u;\n" +
        "    var k: u32 = 0u;\n" +
        "    while (k < " +
        half_s +
        "u) {\n" +
        "      let expv = f32(2u * k) / f32(" +
        d_s +
        ");\n" +
        "      let ang = f32(pos) / pow(" +
        th_s +
        ", expv);\n" +
        "      let ca = cos(ang);\n" +
        "      let sa = sin(ang);\n" +
        "      let x0 = buf_x[base + 2u * k];\n" +
        "      let x1 = buf_x[base + 2u * k + 1u];\n" +
        "      buf_out[base + 2u * k] = x0 * ca - x1 * sa;\n" +
        "      buf_out[base + 2u * k + 1u] = x0 * sa + x1 * ca;\n" +
        "      k = k + 1u;\n" +
        "    }\n" +
        "  }\n" +
        "}\n"
      parse_wgsl_module(src)
    }
    MatMulQuant(m~, n~, k~, weight_dtype=_, group_size~) => {
      let m_s = m.to_string()
      let n_s = n.to_string()
      let k_s = k.to_string()
      let gs_s = (if group_size < 1 { 1 } else { group_size }).to_string()
      let src = "@group(0) @binding(0) var<storage, read> buf_a: array<f32>;\n" +
        "@group(0) @binding(1) var<storage, read> buf_bq: array<f32>;\n" +
        "@group(0) @binding(2) var<storage, read> buf_sc: array<f32>;\n" +
        "@group(0) @binding(3) var<storage, read_write> buf_c: array<f32>;\n" +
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
        "    var kk: u32 = 0u;\n" +
        "    while (kk < " +
        k_s +
        "u) {\n" +
        "      let b_idx = kk * " +
        n_s +
        "u + col;\n" +
        "      let w = buf_bq[b_idx] * buf_sc[b_idx / " +
        gs_s +
        "u];\n" +
        "      acc = acc + buf_a[row * " +
        k_s +
        "u + kk] * w;\n" +
        "      kk = kk + 1u;\n" +
        "    }\n" +
        "    buf_c[row * " +
        n_s +
        "u + col] = acc;\n" +
        "  }\n" +
        "}\n"
      parse_wgsl_module(src)
    }
    FlashAttn(seq_len~, head_dim~) => {
      let s_s = seq_len.to_string()
      let d_s = head_dim.to_string()
      let src = "@group(0) @binding(0) var<storage, read> buf_q: array<f32>;\n" +
        "@group(0) @binding(1) var<storage, read> buf_k: array<f32>;\n" +
        "@group(0) @binding(2) var<storage, read> buf_v: array<f32>;\n" +
        "@group(0) @binding(3) var<storage, read_write> buf_out: array<f32>;\n" +
        "@compute @workgroup_size(16, 1, 1)\n" +
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
        "  let i = gid.x;\n" +
        "  if (i < " +
        s_s +
        "u) {\n" +
        "    let inv_d = 1.0 / sqrt(f32(" +
        d_s +
        "));\n" +
        "    var m: f32 = -1e30;\n" +
        "    var sum_e: f32 = 0.0;\n" +
        "    var j1: u32 = 0u;\n" +
        "    while (j1 < " +
        s_s +
        "u) {\n" +
        "      var dot: f32 = 0.0;\n" +
        "      var d1: u32 = 0u;\n" +
        "      while (d1 < " +
        d_s +
        "u) {\n" +
        "        dot = dot + buf_q[i * " +
        d_s +
        "u + d1] * buf_k[j1 * " +
        d_s +
        "u + d1];\n" +
        "        d1 = d1 + 1u;\n" +
        "      }\n" +
        "      let s = dot * inv_d;\n" +
        "      let nm = max(m, s);\n" +
        "      sum_e = sum_e * exp(m - nm) + exp(s - nm);\n" +
        "      m = nm;\n" +
        "      j1 = j1 + 1u;\n" +
        "    }\n" +
        "    var d2: u32 = 0u;\n" +
        "    while (d2 < " +
        d_s +
        "u) {\n" +
        "      var acc: f32 = 0.0;\n" +
        "      var j2: u32 = 0u;\n" +
        "      while (j2 < " +
        s_s +
        "u) {\n" +
        "        var dot: f32 = 0.0;\n" +
        "        var c: u32 = 0u;\n" +
        "        while (c < " +
        d_s +
        "u) {\n" +
        "          dot = dot + buf_q[i * " +
        d_s +
        "u + c] * buf_k[j2 * " +
        d_s +
        "u + c];\n" +
        "          c = c + 1u;\n" +
        "        }\n" +
        "        acc = acc + exp(dot * inv_d - m) / sum_e * buf_v[j2 * " +
        d_s +
        "u + d2];\n" +
        "        j2 = j2 + 1u;\n" +
        "      }\n" +
        "      buf_out[i * " +
        d_s +
        "u + d2] = acc;\n" +
        "      d2 = d2 + 1u;\n" +
        "    }\n" +
        "  }\n" +
        "}\n"
      parse_wgsl_module(src)
    }
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads~, kv_heads~, window~) => {
      let s_s = seq_len.to_string()
      let d_s = head_dim.to_string()
      let qh_s = q_heads.to_string()
      let kvh_s = kv_heads.to_string()
      let win_s = window.to_string()
      let allow_expr = if causal && window > 0 {
        "(j <= i && (i - j) < " + win_s + "u)"
      } else if causal {
        "(j <= i)"
      } else if window > 0 {
        "((i >= j && (i - j) < " +
        win_s +
        "u) || (j > i && (j - i) < " +
        win_s +
        "u))"
      } else {
        "true"
      }
      let src = "@group(0) @binding(0) var<storage, read> buf_q: array<f32>;\n" +
        "@group(0) @binding(1) var<storage, read> buf_k: array<f32>;\n" +
        "@group(0) @binding(2) var<storage, read> buf_v: array<f32>;\n" +
        "@group(0) @binding(3) var<storage, read_write> buf_out: array<f32>;\n" +
        "@compute @workgroup_size(16, 1, 1)\n" +
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
        "  let row = gid.x;\n" +
        "  if (row < " +
        qh_s +
        "u * " +
        s_s +
        "u) {\n" +
        "    let h = row / " +
        s_s +
        "u;\n" +
        "    let i = row % " +
        s_s +
        "u;\n" +
        "    let kv_h = h * " +
        kvh_s +
        "u / " +
        qh_s +
        "u;\n" +
        "    let q_base = h * " +
        s_s +
        "u * " +
        d_s +
        "u;\n" +
        "    let kv_base = kv_h * " +
        s_s +
        "u * " +
        d_s +
        "u;\n" +
        "    let inv_d = 1.0 / sqrt(f32(" +
        d_s +
        "));\n" +
        "    var m: f32 = -1e30;\n" +
        "    var sum_e: f32 = 0.0;\n" +
        "    var j: u32 = 0u;\n" +
        "    while (j < " +
        s_s +
        "u) {\n" +
        "      if (" +
        allow_expr +
        ") {\n" +
        "        var dot: f32 = 0.0;\n" +
        "        var d1: u32 = 0u;\n" +
        "        while (d1 < " +
        d_s +
        "u) {\n" +
        "          dot = dot + buf_q[q_base + i * " +
        d_s +
        "u + d1] * buf_k[kv_base + j * " +
        d_s +
        "u + d1];\n" +
        "          d1 = d1 + 1u;\n" +
        "        }\n" +
        "        let s = dot * inv_d;\n" +
        "        let nm = max(m, s);\n" +
        "        sum_e = sum_e * exp(m - nm) + exp(s - nm);\n" +
        "        m = nm;\n" +
        "      }\n" +
        "      j = j + 1u;\n" +
        "    }\n" +
        "    var d2: u32 = 0u;\n" +
        "    while (d2 < " +
        d_s +
        "u) {\n" +
        "      var acc: f32 = 0.0;\n" +
        "      j = 0u;\n" +
        "      while (j < " +
        s_s +
        "u) {\n" +
        "        if (" +
        allow_expr +
        ") {\n" +
        "          var dot: f32 = 0.0;\n" +
        "          var c: u32 = 0u;\n" +
        "          while (c < " +
        d_s +
        "u) {\n" +
        "            dot = dot + buf_q[q_base + i * " +
        d_s +
        "u + c] * buf_k[kv_base + j * " +
        d_s +
        "u + c];\n" +
        "            c = c + 1u;\n" +
        "          }\n" +
        "          acc = acc + exp(dot * inv_d - m) / sum_e * buf_v[kv_base + j * " +
        d_s +
        "u + d2];\n" +
        "        }\n" +
        "        j = j + 1u;\n" +
        "      }\n" +
        "      buf_out[q_base + i * " +
        d_s +
        "u + d2] = acc;\n" +
        "      d2 = d2 + 1u;\n" +
        "    }\n" +
        "  }\n" +
        "}\n"
      parse_wgsl_module(src)
    }
    Reindex(out_len~, op~, ..) => {
      let n_s = out_len.to_string()
      let has_b = match op {
        Add | Sub | Mul | Div => true
        Relu | Scale(_) | Fma(_, _) => false
      }
      let rhs_decl = if has_b {
        "@group(0) @binding(1) var<storage, read> buf_rhs: array<f32>;\n@group(0) @binding(2) var<storage, read_write> buf_out: array<f32>;\n"
      } else {
        "@group(0) @binding(1) var<storage, read_write> buf_out: array<f32>;\n"
      }
      let expr = match op {
        Add => "buf_src[idx] + buf_rhs[idx]"
        Sub => "buf_src[idx] - buf_rhs[idx]"
        Mul => "buf_src[idx] * buf_rhs[idx]"
        Div => "buf_src[idx] / buf_rhs[idx]"
        Relu => "max(0.0, buf_src[idx])"
        Scale(s) => "buf_src[idx] * f32(" + s.to_string() + ")"
        Fma(s, bias) =>
          "buf_src[idx] * f32(" +
          s.to_string() +
          ") + f32(" +
          bias.to_string() +
          ")"
      }
      let src = "@group(0) @binding(0) var<storage, read> buf_src: array<f32>;\n" +
        rhs_decl +
        "@compute @workgroup_size(64, 1, 1)\n" +
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
        "  let idx = gid.x;\n" +
        "  if (idx < " +
        n_s +
        "u) {\n" +
        "    buf_out[idx] = " +
        expr +
        ";\n" +
        "  }\n" +
        "}\n"
      parse_wgsl_module(src)
    }
    ReindexReduce(rows~, cols~, op~, reduce~, ..) => {
      let r_s = rows.to_string()
      let c_s = cols.to_string()
      let has_b = match op {
        Add | Sub | Mul | Div => true
        Relu | Scale(_) | Fma(_, _) => false
      }
      let rhs_decl = if has_b {
        "@group(0) @binding(1) var<storage, read> buf_rhs: array<f32>;\n@group(0) @binding(2) var<storage, read_write> buf_out: array<f32>;\n"
      } else {
        "@group(0) @binding(1) var<storage, read_write> buf_out: array<f32>;\n"
      }
      let val_expr = match op {
        Add => "buf_src[idx] + buf_rhs[idx]"
        Sub => "buf_src[idx] - buf_rhs[idx]"
        Mul => "buf_src[idx] * buf_rhs[idx]"
        Div => "buf_src[idx] / buf_rhs[idx]"
        Relu => "max(0.0, buf_src[idx])"
        Scale(s) => "buf_src[idx] * f32(" + s.to_string() + ")"
        Fma(s, bias) =>
          "buf_src[idx] * f32(" +
          s.to_string() +
          ") + f32(" +
          bias.to_string() +
          ")"
      }
      let (init_s, acc_expr) = match reduce {
        Sum => ("0.0", "acc + v")
        Max => ("-1e30", "max(acc, v)")
        Min => ("1e30", "min(acc, v)")
      }
      let src = "@group(0) @binding(0) var<storage, read> buf_src: array<f32>;\n" +
        rhs_decl +
        "@compute @workgroup_size(64, 1, 1)\n" +
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n" +
        "  let r = gid.x;\n" +
        "  if (r < " +
        r_s +
        "u) {\n" +
        "    var acc: f32 = " +
        init_s +
        ";\n" +
        "    var c: u32 = 0u;\n" +
        "    while (c < " +
        c_s +
        "u) {\n" +
        "      let idx = r * " +
        c_s +
        "u + c;\n" +
        "      let v = " +
        val_expr +
        ";\n" +
        "      acc = " +
        acc_expr +
        ";\n" +
        "      c = c + 1u;\n" +
        "    }\n" +
        "    buf_out[r] = acc;\n" +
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

///|
/// Emit WGSL source with optional WebGPU `subgroups` intra-warp reduction
/// primitives (`subgroupAdd` / `subgroupMax`). When `subgroups` is `false` or
/// `spec.op` is not a reduction op, falls back to the validated `emit_wgsl` path.
pub fn emit_wgsl_subgroups(
  spec : @kernel.KernelSpec,
  subgroups~ : Bool = true,
) -> String raise @kernel.Refused {
  if !subgroups {
    return emit_wgsl(spec)
  }
  match spec.op {
    RmsNorm(rows~, cols~, eps~) => {
      let r_s = rows.to_string()
      let c_s = cols.to_string()
      let e_s = eps.to_string()
      "enable subgroups;\n" +
      "@group(0) @binding(0) var<storage, read> buf_x: array<f32>;\n" +
      "@group(0) @binding(1) var<storage, read> buf_w: array<f32>;\n" +
      "@group(0) @binding(2) var<storage, read_write> buf_out: array<f32>;\n" +
      "@compute @workgroup_size(64, 1, 1)\n" +
      "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {\n" +
      "  let r = gid.x / 64u;\n" +
      "  if (r < " +
      r_s +
      "u) {\n" +
      "    var sq: f32 = 0.0;\n" +
      "    for (var c: u32 = lane; c < " +
      c_s +
      "u; c = c + 64u) {\n" +
      "      let v = buf_x[r * " +
      c_s +
      "u + c];\n" +
      "      sq = sq + v * v;\n" +
      "    }\n" +
      "    let total = subgroupAdd(sq);\n" +
      "    let inv = 1.0 / sqrt(total / f32(" +
      c_s +
      ") + " +
      e_s +
      ");\n" +
      "    for (var c: u32 = lane; c < " +
      c_s +
      "u; c = c + 64u) {\n" +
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
      "@group(0) @binding(0) var<storage, read> buf_x: array<f32>;\n" +
      "@group(0) @binding(1) var<storage, read_write> buf_out: array<f32>;\n" +
      "@compute @workgroup_size(64, 1, 1)\n" +
      "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {\n" +
      "  let r = gid.x / 64u;\n" +
      "  if (r < " +
      r_s +
      "u) {\n" +
      "    var local_max: f32 = -1e30;\n" +
      "    for (var c: u32 = lane; c < " +
      c_s +
      "u; c = c + 64u) {\n" +
      "      local_max = max(local_max, buf_x[r * " +
      c_s +
      "u + c]);\n" +
      "    }\n" +
      "    let row_max = subgroupMax(local_max);\n" +
      "    var local_sum: f32 = 0.0;\n" +
      "    for (var c: u32 = lane; c < " +
      c_s +
      "u; c = c + 64u) {\n" +
      "      let e = exp(buf_x[r * " +
      c_s +
      "u + c] - row_max);\n" +
      "      buf_out[r * " +
      c_s +
      "u + c] = e;\n" +
      "      local_sum = local_sum + e;\n" +
      "    }\n" +
      "    let row_sum = subgroupAdd(local_sum);\n" +
      "    for (var c: u32 = lane; c < " +
      c_s +
      "u; c = c + 64u) {\n" +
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
