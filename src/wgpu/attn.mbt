// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Emit dot product `q[h, i, :] . k[kv_h, phys_j, :] * scale + alibi_bias`.
fn emit_attn_score(
  ib : @build.FunctionBuilder,
  u32_ty : @moonnaga.Handle,
  f32_ty : @moonnaga.Handle,
  buf_q : @moonnaga.Handle,
  buf_k : @moonnaga.Handle,
  q_base : @moonnaga.Handle,
  kv_base : @moonnaga.Handle,
  i : @moonnaga.Handle,
  j : @moonnaga.Handle,
  d_u : @moonnaga.Handle,
  inv_d : @moonnaga.Handle,
  alibi_slope : Double,
  dot_name : String,
  idx_name : String,
) -> @moonnaga.Handle {
  let dot = ib.local_var(dot_name, f32_ty, init=ib.const_f32(0.0F))
  let d_var = ib.local_var(idx_name, u32_ty, init=ib.const_u32(0U))
  let end_d = ib.binary(@moonnaga.GreaterEqual, ib.load(d_var), d_u)
  ib.loop_body(
    fn(db) {
      let d = db.load(d_var)
      db.if_then(db.binary(@moonnaga.Less, d, d_u), fn(eb) {
        let qi = eb.binary(
          @moonnaga.Add,
          q_base,
          eb.binary(@moonnaga.Add, eb.binary(@moonnaga.Multiply, i, d_u), d),
        )
        let ki = eb.binary(
          @moonnaga.Add,
          kv_base,
          eb.binary(@moonnaga.Add, eb.binary(@moonnaga.Multiply, j, d_u), d),
        )
        let p = eb.binary(
          @moonnaga.Multiply,
          eb.load(eb.access(eb.global_ptr(buf_q), qi)),
          eb.load(eb.access(eb.global_ptr(buf_k), ki)),
        )
        eb.store(dot, eb.binary(@moonnaga.Add, eb.load(dot), p))
      })
    },
    continuing_fn=fn(cb) {
      cb.store(
        d_var,
        cb.binary(@moonnaga.Add, cb.load(d_var), cb.const_u32(1U)),
      )
    },
    break_if=end_d,
  )
  let scaled = ib.binary(@moonnaga.Multiply, ib.load(dot), inv_d)
  if alibi_slope != 0.0 {
    let dist = ib.select(
      ib.binary(@moonnaga.GreaterEqual, i, j),
      ib.binary(@moonnaga.Subtract, i, j),
      ib.binary(@moonnaga.Subtract, j, i),
    )
    let bias = ib.binary(
      @moonnaga.Multiply,
      ib.const_f32(Float::from_double(-alibi_slope)),
      ib.cast(dist, @moonnaga.scalar_f32),
    )
    ib.binary(@moonnaga.Add, scaled, bias)
  } else {
    scaled
  }
}

///|
/// Emit boundary mask check for optional causal and local sliding window attention.
fn emit_attn_mask(
  lb : @build.FunctionBuilder,
  i : @moonnaga.Handle,
  j : @moonnaga.Handle,
  s_u : @moonnaga.Handle,
  causal : Bool,
  window : Int32,
) -> @moonnaga.Handle {
  let allow = if causal {
    lb.binary(@moonnaga.LessEqual, j, i)
  } else {
    lb.binary(@moonnaga.Less, j, s_u)
  }
  if window > 0 {
    let w_u = lb.const_u32(window.reinterpret_as_uint())
    let diff = lb.select(
      lb.binary(@moonnaga.GreaterEqual, i, j),
      lb.binary(@moonnaga.Subtract, i, j),
      lb.binary(@moonnaga.Subtract, j, i),
    )
    lb.binary(@moonnaga.LogicalAnd, allow, lb.binary(@moonnaga.Less, diff, w_u))
  } else {
    allow
  }
}

///|
/// Typed `@moonnaga/build` AST generator for FlashAttention / FlashAttention-3
/// online rescaling softmax with optional causal mask, GQA/MQA, sliding window,
/// ALiBi slope, FP8 scaling, and `PagedKv` indirect page table lookup.
fn build_flash_attn_module(
  seq_len : Int32,
  head_dim : Int32,
  causal : Bool,
  q_heads : Int32,
  kv_heads : Int32,
  window : Int32,
  wg_x : Int32,
  alibi_slope~ : Double = 0.0,
  page_size~ : Int32 = 16,
  paged_kv~ : Bool = false,
  fp8_scale~ : Double = 1.0,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let u32_ty = mb.ty_u32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_q = mb.add_storage_buffer(
    "buf_q",
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_k = mb.add_storage_buffer(
    "buf_k",
    group=0,
    binding=1,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_v = mb.add_storage_buffer(
    "buf_v",
    group=0,
    binding=2,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_pt = if paged_kv {
    Some(
      mb.add_storage_buffer(
        "buf_pt",
        group=0,
        binding=3,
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
    binding=if paged_kv { 4 } else { 3 },
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  let total_rows = q_heads * seq_len
  let ps = if page_size < 1 { 16 } else { page_size }
  let scale_val = Float::from_double(fp8_scale / head_dim.to_double().sqrt())
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let row = fb.access_index(gid, 0)
    fb.if_then(
      fb.binary(
        @moonnaga.Less,
        row,
        fb.const_u32(total_rows.reinterpret_as_uint()),
      ),
      fn(b) {
        let s_u = b.const_u32(seq_len.reinterpret_as_uint())
        let d_u = b.const_u32(head_dim.reinterpret_as_uint())
        let qh_u = b.const_u32(q_heads.reinterpret_as_uint())
        let kvh_u = b.const_u32(kv_heads.reinterpret_as_uint())
        let ps_u = b.const_u32(ps.reinterpret_as_uint())
        let h = b.binary(@moonnaga.Divide, row, s_u)
        let i = b.binary(@moonnaga.Modulo, row, s_u)
        let kv_h = b.binary(
          @moonnaga.Divide,
          b.binary(@moonnaga.Multiply, h, kvh_u),
          qh_u,
        )
        let q_base = b.binary(
          @moonnaga.Multiply,
          h,
          b.binary(@moonnaga.Multiply, s_u, d_u),
        )
        let kv_base = b.binary(
          @moonnaga.Multiply,
          kv_h,
          b.binary(@moonnaga.Multiply, s_u, d_u),
        )
        let inv_d = b.const_f32(scale_val)
        let resolve_j = fn(rb : @build.FunctionBuilder, j : @moonnaga.Handle) {
          match buf_pt {
            Some(pt) => {
              let blk = rb.binary(@moonnaga.Divide, j, ps_u)
              let off = rb.binary(@moonnaga.Modulo, j, ps_u)
              let pb = rb.cast(
                rb.load(rb.access(rb.global_ptr(pt), blk)),
                @moonnaga.scalar_u32,
              )
              rb.binary(
                @moonnaga.Add,
                rb.binary(@moonnaga.Multiply, pb, ps_u),
                off,
              )
            }
            None => j
          }
        }
        let m_var = b.local_var("m", f32_ty, init=b.const_f32(-1.0e30F))
        let l_var = b.local_var("l", f32_ty, init=b.const_f32(0.0F))
        let j1 = b.local_var("j1", u32_ty, init=b.const_u32(0U))
        let end_j1 = b.binary(@moonnaga.GreaterEqual, b.load(j1), s_u)
        b.loop_body(
          fn(lb) {
            let j = lb.load(j1)
            lb.if_then(emit_attn_mask(lb, i, j, s_u, causal, window), fn(ib) {
              let pj = resolve_j(ib, j)
              let s = emit_attn_score(
                ib, u32_ty, f32_ty, buf_q, buf_k, q_base, kv_base, i, pj, d_u, inv_d,
                alibi_slope, "dot1", "d1",
              )
              let old_m = ib.load(m_var)
              let nm = ib.math(@moonnaga.Max, old_m, arg1=s)
              let alpha = ib.math(
                @moonnaga.Exp,
                ib.binary(@moonnaga.Subtract, old_m, nm),
              )
              let p_j = ib.math(
                @moonnaga.Exp,
                ib.binary(@moonnaga.Subtract, s, nm),
              )
              ib.store(
                l_var,
                ib.binary(
                  @moonnaga.Add,
                  ib.binary(@moonnaga.Multiply, ib.load(l_var), alpha),
                  p_j,
                ),
              )
              ib.store(m_var, nm)
            })
          },
          continuing_fn=fn(cb) {
            cb.store(
              j1,
              cb.binary(@moonnaga.Add, cb.load(j1), cb.const_u32(1U)),
            )
          },
          break_if=end_j1,
        )
        let denom = b.math(
          @moonnaga.Max,
          b.load(l_var),
          arg1=b.const_f32(1.0e-12F),
        )
        let d2 = b.local_var("d2", u32_ty, init=b.const_u32(0U))
        let end_d2 = b.binary(@moonnaga.GreaterEqual, b.load(d2), d_u)
        b.loop_body(
          fn(lb) {
            let d = lb.load(d2)
            lb.if_then(lb.binary(@moonnaga.Less, d, d_u), fn(ib) {
              let acc = ib.local_var("acc", f32_ty, init=ib.const_f32(0.0F))
              let j2 = ib.local_var("j2", u32_ty, init=ib.const_u32(0U))
              let end_j2 = ib.binary(@moonnaga.GreaterEqual, ib.load(j2), s_u)
              ib.loop_body(
                fn(jb) {
                  let j = jb.load(j2)
                  jb.if_then(emit_attn_mask(jb, i, j, s_u, causal, window), fn(
                    eb,
                  ) {
                    let pj = resolve_j(eb, j)
                    let s = emit_attn_score(
                      eb, u32_ty, f32_ty, buf_q, buf_k, q_base, kv_base, i, pj, d_u,
                      inv_d, alibi_slope, "dot2", "d3",
                    )
                    let w = eb.math(
                      @moonnaga.Exp,
                      eb.binary(@moonnaga.Subtract, s, eb.load(m_var)),
                    )
                    let vi = eb.binary(
                      @moonnaga.Add,
                      kv_base,
                      eb.binary(
                        @moonnaga.Add,
                        eb.binary(@moonnaga.Multiply, pj, d_u),
                        d,
                      ),
                    )
                    eb.store(
                      acc,
                      eb.binary(
                        @moonnaga.Add,
                        eb.load(acc),
                        eb.binary(
                          @moonnaga.Multiply,
                          eb.binary(@moonnaga.Divide, w, denom),
                          eb.load(eb.access(eb.global_ptr(buf_v), vi)),
                        ),
                      ),
                    )
                  })
                },
                continuing_fn=fn(cb) {
                  cb.store(
                    j2,
                    cb.binary(@moonnaga.Add, cb.load(j2), cb.const_u32(1U)),
                  )
                },
                break_if=end_j2,
              )
              let oi = ib.binary(
                @moonnaga.Add,
                q_base,
                ib.binary(
                  @moonnaga.Add,
                  ib.binary(@moonnaga.Multiply, i, d_u),
                  d,
                ),
              )
              ib.store(ib.access(ib.global_ptr(buf_out), oi), ib.load(acc))
            })
          },
          continuing_fn=fn(cb) {
            cb.store(
              d2,
              cb.binary(@moonnaga.Add, cb.load(d2), cb.const_u32(1U)),
            )
          },
          break_if=end_d2,
        )
      },
    )
    fb.return_void()
  })
  mb.finish()
}
