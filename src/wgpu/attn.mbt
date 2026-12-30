// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Typed `@moonnaga/build` AST generator for FlashAttention / FlashAttention-3
/// online rescaling softmax with optional causal mask, GQA/MQA, and sliding window.
fn build_flash_attn_module(
  seq_len : Int32,
  head_dim : Int32,
  causal : Bool,
  q_heads : Int32,
  kv_heads : Int32,
  window : Int32,
  wg_x : Int32,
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
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=3,
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  let total_rows = q_heads * seq_len
  let scale_val = Float::from_double(1.0 / head_dim.to_double().sqrt())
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
        let m_var = b.local_var("m", f32_ty, init=b.const_f32(-1.0e30F))
        let l_var = b.local_var("l", f32_ty, init=b.const_f32(0.0F))
        let j1 = b.local_var("j1", u32_ty, init=b.const_u32(0U))
        let end_j1 = b.binary(@moonnaga.GreaterEqual, b.load(j1), s_u)
        b.loop_body(
          fn(lb) {
            let j = lb.load(j1)
            let allow = if causal {
              lb.binary(@moonnaga.LessEqual, j, i)
            } else {
              lb.binary(@moonnaga.Less, j, s_u)
            }
            let allow2 = if window > 0 {
              let w_u = lb.const_u32(window.reinterpret_as_uint())
              let diff = lb.select(
                lb.binary(@moonnaga.GreaterEqual, i, j),
                lb.binary(@moonnaga.Subtract, i, j),
                lb.binary(@moonnaga.Subtract, j, i),
              )
              lb.binary(
                @moonnaga.LogicalAnd,
                allow,
                lb.binary(@moonnaga.Less, diff, w_u),
              )
            } else {
              allow
            }
            lb.if_then(allow2, fn(ib) {
              let dot = ib.local_var("dot", f32_ty, init=ib.const_f32(0.0F))
              let d1 = ib.local_var("d1", u32_ty, init=ib.const_u32(0U))
              let end_d1 = ib.binary(@moonnaga.GreaterEqual, ib.load(d1), d_u)
              ib.loop_body(
                fn(db) {
                  let d = db.load(d1)
                  db.if_then(db.binary(@moonnaga.Less, d, d_u), fn(eb) {
                    let qi = eb.binary(
                      @moonnaga.Add,
                      q_base,
                      eb.binary(
                        @moonnaga.Add,
                        eb.binary(@moonnaga.Multiply, i, d_u),
                        d,
                      ),
                    )
                    let ki = eb.binary(
                      @moonnaga.Add,
                      kv_base,
                      eb.binary(
                        @moonnaga.Add,
                        eb.binary(@moonnaga.Multiply, j, d_u),
                        d,
                      ),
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
                    d1,
                    cb.binary(@moonnaga.Add, cb.load(d1), cb.const_u32(1U)),
                  )
                },
                break_if=end_d1,
              )
              let s = ib.binary(@moonnaga.Multiply, ib.load(dot), inv_d)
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
                  let allow = if causal {
                    jb.binary(@moonnaga.LessEqual, j, i)
                  } else {
                    jb.binary(@moonnaga.Less, j, s_u)
                  }
                  jb.if_then(allow, fn(eb) {
                    let vi = eb.binary(
                      @moonnaga.Add,
                      kv_base,
                      eb.binary(
                        @moonnaga.Add,
                        eb.binary(@moonnaga.Multiply, j, d_u),
                        d,
                      ),
                    )
                    let w = eb.math(
                      @moonnaga.Exp,
                      eb.binary(
                        @moonnaga.Subtract,
                        eb.const_f32(0.0F),
                        eb.load(m_var),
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

///|
/// Typed `@moonnaga/build` AST generator for row-wise associative prefix scan.
fn build_scan_module(
  rows : Int32,
  cols : Int32,
  wg_x : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let u32_ty = mb.ty_u32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_x = mb.add_storage_buffer(
    "buf_x",
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=1,
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let r = fb.access_index(gid, 0)
    fb.if_then(
      fb.binary(@moonnaga.Less, r, fb.const_u32(rows.reinterpret_as_uint())),
      fn(b) {
        let c_u = b.const_u32(cols.reinterpret_as_uint())
        let base = b.binary(@moonnaga.Multiply, r, c_u)
        let acc = b.local_var("acc", f32_ty, init=b.const_f32(0.0F))
        let ci = b.local_var("c", u32_ty, init=b.const_u32(0U))
        let end_c = b.binary(@moonnaga.GreaterEqual, b.load(ci), c_u)
        b.loop_body(
          fn(lb) {
            let c = lb.load(ci)
            lb.if_then(lb.binary(@moonnaga.Less, c, c_u), fn(ib) {
              let idx = ib.binary(@moonnaga.Add, base, c)
              let v = ib.load(ib.access(ib.global_ptr(buf_x), idx))
              let next = ib.binary(@moonnaga.Add, ib.load(acc), v)
              ib.store(acc, next)
              ib.store(ib.access(ib.global_ptr(buf_out), idx), next)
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
      },
    )
    fb.return_void()
  })
  mb.finish()
}
