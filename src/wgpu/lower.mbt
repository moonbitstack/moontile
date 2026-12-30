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
fn build_elem_expr(
  b : @build.FunctionBuilder,
  op : @kernel.ElemOp,
  av : @moonnaga.Handle,
  bv : @moonnaga.Handle?,
) -> @moonnaga.Handle {
  match (op, bv) {
    (Add, Some(r)) => b.binary(@moonnaga.Add, av, r)
    (Sub, Some(r)) => b.binary(@moonnaga.Subtract, av, r)
    (Mul, Some(r)) => b.binary(@moonnaga.Multiply, av, r)
    (Div, Some(r)) => b.binary(@moonnaga.Divide, av, r)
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
}

///|
fn elem_has_rhs(op : @kernel.ElemOp) -> Bool {
  match op {
    Add | Sub | Mul | Div => true
    Relu | Scale(_) | Fma(_, _) => false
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
  let has_b = elem_has_rhs(op)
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
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=if has_b { 2 } else { 1 },
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let idx = fb.access_index(gid, 0)
    let cond = fb.binary(
      @moonnaga.Less,
      idx,
      fb.const_u32(len.reinterpret_as_uint()),
    )
    fb.if_then(cond, fn(b) {
      let av = b.load(b.access(b.global_ptr(buf_a), idx))
      let bv = match buf_b {
        Some(bb) => Some(b.load(b.access(b.global_ptr(bb), idx)))
        None => None
      }
      b.store(
        b.access(b.global_ptr(buf_out), idx),
        build_elem_expr(b, op, av, bv),
      )
    })
    fb.return_void()
  })
  mb.finish()
}

///|
fn build_reindex_module(
  out_len : Int32,
  op : @kernel.ElemOp,
  wg_x : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_src = mb.add_storage_buffer(
    "buf_src",
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let has_b = elem_has_rhs(op)
  let buf_rhs = if has_b {
    Some(
      mb.add_storage_buffer(
        "buf_rhs",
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
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=if has_b { 2 } else { 1 },
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let idx = fb.access_index(gid, 0)
    fb.if_then(
      fb.binary(
        @moonnaga.Less,
        idx,
        fb.const_u32(out_len.reinterpret_as_uint()),
      ),
      fn(b) {
        let av = b.load(b.access(b.global_ptr(buf_src), idx))
        let bv = match buf_rhs {
          Some(bb) => Some(b.load(b.access(b.global_ptr(bb), idx)))
          None => None
        }
        b.store(
          b.access(b.global_ptr(buf_out), idx),
          build_elem_expr(b, op, av, bv),
        )
      },
    )
    fb.return_void()
  })
  mb.finish()
}

///|
fn build_reindex_reduce_module(
  rows : Int32,
  cols : Int32,
  op : @kernel.ElemOp,
  reduce : @kernel.ReduceKind,
  wg_x : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let u32_ty = mb.ty_u32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_src = mb.add_storage_buffer(
    "buf_src",
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let has_b = elem_has_rhs(op)
  let buf_rhs = if has_b {
    Some(
      mb.add_storage_buffer(
        "buf_rhs",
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
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=if has_b { 2 } else { 1 },
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  let init_f = match reduce {
    Sum => 0.0F
    Max => -1.0e30F
    Min => 1.0e30F
  }
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let r = fb.access_index(gid, 0)
    fb.if_then(
      fb.binary(@moonnaga.Less, r, fb.const_u32(rows.reinterpret_as_uint())),
      fn(b) {
        let c_u = b.const_u32(cols.reinterpret_as_uint())
        let base = b.binary(@moonnaga.Multiply, r, c_u)
        let acc = b.local_var("acc", f32_ty, init=b.const_f32(init_f))
        let ci = b.local_var("c", u32_ty, init=b.const_u32(0U))
        let end_c = b.binary(@moonnaga.GreaterEqual, b.load(ci), c_u)
        b.loop_body(
          fn(lb) {
            let c = lb.load(ci)
            lb.if_then(lb.binary(@moonnaga.Less, c, c_u), fn(ib) {
              let idx = ib.binary(@moonnaga.Add, base, c)
              let av = ib.load(ib.access(ib.global_ptr(buf_src), idx))
              let bv = match buf_rhs {
                Some(bb) => Some(ib.load(ib.access(ib.global_ptr(bb), idx)))
                None => None
              }
              let val = build_elem_expr(ib, op, av, bv)
              let cur = ib.load(acc)
              let next = match reduce {
                Sum => ib.binary(@moonnaga.Add, cur, val)
                Max => ib.math(@moonnaga.Max, cur, arg1=val)
                Min => ib.math(@moonnaga.Min, cur, arg1=val)
              }
              ib.store(acc, next)
            })
          },
          continuing_fn=fn(cb) {
            cb.store(
              ci,
              cb.binary(@moonnaga.Add, cb.load(ci), cb.const_u32(1U)),
            )
          },
          break_if=end_c,
        )
        b.store(b.access(b.global_ptr(buf_out), r), b.load(acc))
      },
    )
    fb.return_void()
  })
  mb.finish()
}

///|
/// Build a validated `@moonnaga.Module` for `spec` using 100% typed
/// `@moonnaga/build` IR construction (zero WGSL string concatenation for built-in ops;
/// only `KernelTier::Raw` parses user-supplied WGSL).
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
    Gemm(m~, n~, k~) => build_gemm_module(m, n, k, wg_x, wg_y, spec.tier)
    MatMulQuant(m~, n~, k~, group_size~, ..) =>
      build_matmul_quant_module(m, n, k, group_size, wg_x, wg_y)
    RmsNorm(rows~, cols~, eps~) => build_rmsnorm_module(rows, cols, eps, wg_x)
    Softmax(rows~, cols~) => build_softmax_module(rows, cols, wg_x)
    Rope(seq_len~, head_dim~, theta~) =>
      build_rope_module(seq_len, head_dim, theta, wg_x)
    FlashAttn(seq_len~, head_dim~) =>
      build_flash_attn_module(seq_len, head_dim, false, 1, 1, 0, wg_x)
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads~, kv_heads~, window~) =>
      build_flash_attn_module(
        seq_len, head_dim, causal, q_heads, kv_heads, window, wg_x,
      )
    FlashAttn3(
      seq_len~,
      head_dim~,
      causal~,
      q_heads~,
      kv_heads~,
      window~,
      alibi_slope~,
      page_size~,
      paged_kv~,
      fp8_scale~,
    ) =>
      build_flash_attn_module(
        seq_len,
        head_dim,
        causal,
        q_heads,
        kv_heads,
        window,
        wg_x,
        alibi_slope~,
        page_size~,
        paged_kv~,
        fp8_scale~,
      )
    Reindex(out_len~, op~, ..) => build_reindex_module(out_len, op, wg_x)
    ReindexReduce(rows~, cols~, op~, reduce~, ..) =>
      build_reindex_reduce_module(rows, cols, op, reduce, wg_x)
    AssocScan(rows~, cols~, scan_op~) =>
      build_assoc_scan_module(rows, cols, scan_op, wg_x)
    ChunkSsm(seq_len~, state_dim~, ..) =>
      build_chunk_ssm_module(seq_len, state_dim, wg_x)
    Program(prog) => build_program_module(prog, wg_x)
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
  match @valid.validate(shader, capabilities=@valid.capabilities_all) {
    Ok(_) => @wgsl.write_module(shader)
    Err(err) =>
      raise @kernel.Refused::BackendFailure(
        "naga validate failed: " + err.message,
      )
  }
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
