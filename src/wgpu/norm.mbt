// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn build_rmsnorm_module(
  rows : Int32,
  cols : Int32,
  eps : Double,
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
  let buf_w = mb.add_storage_buffer(
    "buf_w",
    group=0,
    binding=1,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=2,
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let r = fb.access_index(gid, 0)
    let r_ok = fb.binary(
      @moonnaga.Less,
      r,
      fb.const_u32(rows.reinterpret_as_uint()),
    )
    fb.if_then(r_ok, fn(b) {
      let c_u = b.const_u32(cols.reinterpret_as_uint())
      let base = b.binary(@moonnaga.Multiply, r, c_u)
      let sq = b.local_var("sq", f32_ty, init=b.const_f32(0.0F))
      let ci = b.local_var("c", u32_ty, init=b.const_u32(0U))
      let end_c = b.binary(@moonnaga.GreaterEqual, b.load(ci), c_u)
      b.loop_body(
        fn(lb) {
          let c = lb.load(ci)
          let ok = lb.binary(@moonnaga.Less, c, c_u)
          lb.if_then(ok, fn(ib) {
            let v = ib.load(
              ib.access(ib.global_ptr(buf_x), ib.binary(@moonnaga.Add, base, c)),
            )
            ib.store(
              sq,
              ib.binary(
                @moonnaga.Add,
                ib.load(sq),
                ib.binary(@moonnaga.Multiply, v, v),
              ),
            )
          })
        },
        continuing_fn=fn(cb) {
          cb.store(ci, cb.binary(@moonnaga.Add, cb.load(ci), cb.const_u32(1U)))
        },
        break_if=end_c,
      )
      let mean_sq = b.binary(
        @moonnaga.Divide,
        b.load(sq),
        b.const_f32(Float::from_int(cols)),
      )
      let inv = b.binary(
        @moonnaga.Divide,
        b.const_f32(1.0F),
        b.math(
          @moonnaga.Sqrt,
          b.binary(@moonnaga.Add, mean_sq, b.const_f32(Float::from_double(eps))),
        ),
      )
      let co = b.local_var("co", u32_ty, init=b.const_u32(0U))
      let end_co = b.binary(@moonnaga.GreaterEqual, b.load(co), c_u)
      b.loop_body(
        fn(lb) {
          let c = lb.load(co)
          let ok = lb.binary(@moonnaga.Less, c, c_u)
          lb.if_then(ok, fn(ib) {
            let idx = ib.binary(@moonnaga.Add, base, c)
            let xv = ib.load(ib.access(ib.global_ptr(buf_x), idx))
            let wv = ib.load(ib.access(ib.global_ptr(buf_w), c))
            let normed = ib.binary(
              @moonnaga.Multiply,
              ib.binary(@moonnaga.Multiply, xv, inv),
              wv,
            )
            ib.store(ib.access(ib.global_ptr(buf_out), idx), normed)
          })
        },
        continuing_fn=fn(cb) {
          cb.store(co, cb.binary(@moonnaga.Add, cb.load(co), cb.const_u32(1U)))
        },
        break_if=end_co,
      )
    })
    fb.return_void()
  })
  mb.finish()
}

///|
fn build_softmax_module(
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
    let r_ok = fb.binary(
      @moonnaga.Less,
      r,
      fb.const_u32(rows.reinterpret_as_uint()),
    )
    fb.if_then(r_ok, fn(b) {
      let c_u = b.const_u32(cols.reinterpret_as_uint())
      let base = b.binary(@moonnaga.Multiply, r, c_u)
      let max_v = b.local_var("max_v", f32_ty, init=b.const_f32(-1.0e30F))
      let sum_e = b.local_var("sum_e", f32_ty, init=b.const_f32(0.0F))
      let c1 = b.local_var("c1", u32_ty, init=b.const_u32(0U))
      let end1 = b.binary(@moonnaga.GreaterEqual, b.load(c1), c_u)
      b.loop_body(
        fn(lb) {
          let c = lb.load(c1)
          lb.if_then(lb.binary(@moonnaga.Less, c, c_u), fn(ib) {
            let v = ib.load(
              ib.access(ib.global_ptr(buf_x), ib.binary(@moonnaga.Add, base, c)),
            )
            ib.store(max_v, ib.math(@moonnaga.Max, ib.load(max_v), arg1=v))
          })
        },
        continuing_fn=fn(cb) {
          cb.store(c1, cb.binary(@moonnaga.Add, cb.load(c1), cb.const_u32(1U)))
        },
        break_if=end1,
      )
      let c2 = b.local_var("c2", u32_ty, init=b.const_u32(0U))
      let end2 = b.binary(@moonnaga.GreaterEqual, b.load(c2), c_u)
      b.loop_body(
        fn(lb) {
          let c = lb.load(c2)
          lb.if_then(lb.binary(@moonnaga.Less, c, c_u), fn(ib) {
            let idx = ib.binary(@moonnaga.Add, base, c)
            let e = ib.math(
              @moonnaga.Exp,
              ib.binary(
                @moonnaga.Subtract,
                ib.load(ib.access(ib.global_ptr(buf_x), idx)),
                ib.load(max_v),
              ),
            )
            ib.store(ib.access(ib.global_ptr(buf_out), idx), e)
            ib.store(sum_e, ib.binary(@moonnaga.Add, ib.load(sum_e), e))
          })
        },
        continuing_fn=fn(cb) {
          cb.store(c2, cb.binary(@moonnaga.Add, cb.load(c2), cb.const_u32(1U)))
        },
        break_if=end2,
      )
      let c3 = b.local_var("c3", u32_ty, init=b.const_u32(0U))
      let end3 = b.binary(@moonnaga.GreaterEqual, b.load(c3), c_u)
      b.loop_body(
        fn(lb) {
          let c = lb.load(c3)
          lb.if_then(lb.binary(@moonnaga.Less, c, c_u), fn(ib) {
            let idx = ib.binary(@moonnaga.Add, base, c)
            let cur = ib.load(ib.access(ib.global_ptr(buf_out), idx))
            ib.store(
              ib.access(ib.global_ptr(buf_out), idx),
              ib.binary(@moonnaga.Divide, cur, ib.load(sum_e)),
            )
          })
        },
        continuing_fn=fn(cb) {
          cb.store(c3, cb.binary(@moonnaga.Add, cb.load(c3), cb.const_u32(1U)))
        },
        break_if=end3,
      )
    })
    fb.return_void()
  })
  mb.finish()
}

///|
fn build_rope_module(
  seq_len : Int32,
  head_dim : Int32,
  theta : Double,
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
  let half = head_dim / 2
  mb.add_compute_entry("main", (wg_x, 1, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let pos = fb.access_index(gid, 0)
    fb.if_then(
      fb.binary(
        @moonnaga.Less,
        pos,
        fb.const_u32(seq_len.reinterpret_as_uint()),
      ),
      fn(b) {
        let base = b.binary(
          @moonnaga.Multiply,
          pos,
          b.const_u32(head_dim.reinterpret_as_uint()),
        )
        let k_var = b.local_var("k", u32_ty, init=b.const_u32(0U))
        let half_u = b.const_u32(half.reinterpret_as_uint())
        let end_k = b.binary(@moonnaga.GreaterEqual, b.load(k_var), half_u)
        b.loop_body(
          fn(lb) {
            let k = lb.load(k_var)
            lb.if_then(lb.binary(@moonnaga.Less, k, half_u), fn(ib) {
              let two_k = ib.binary(@moonnaga.Multiply, ib.const_u32(2U), k)
              let expv = ib.binary(
                @moonnaga.Divide,
                ib.cast(two_k, @moonnaga.scalar_f32),
                ib.const_f32(Float::from_int(head_dim)),
              )
              let ang = ib.binary(
                @moonnaga.Divide,
                ib.cast(pos, @moonnaga.scalar_f32),
                ib.math(
                  @moonnaga.Pow,
                  ib.const_f32(Float::from_double(theta)),
                  arg1=expv,
                ),
              )
              let ca = ib.math(@moonnaga.Cos, ang)
              let sa = ib.math(@moonnaga.Sin, ang)
              let i0 = ib.binary(@moonnaga.Add, base, two_k)
              let i1 = ib.binary(@moonnaga.Add, i0, ib.const_u32(1U))
              let x0 = ib.load(ib.access(ib.global_ptr(buf_x), i0))
              let x1 = ib.load(ib.access(ib.global_ptr(buf_x), i1))
              ib.store(
                ib.access(ib.global_ptr(buf_out), i0),
                ib.binary(
                  @moonnaga.Subtract,
                  ib.binary(@moonnaga.Multiply, x0, ca),
                  ib.binary(@moonnaga.Multiply, x1, sa),
                ),
              )
              ib.store(
                ib.access(ib.global_ptr(buf_out), i1),
                ib.binary(
                  @moonnaga.Add,
                  ib.binary(@moonnaga.Multiply, x0, sa),
                  ib.binary(@moonnaga.Multiply, x1, ca),
                ),
              )
            })
          },
          continuing_fn=fn(cb) {
            cb.store(
              k_var,
              cb.binary(@moonnaga.Add, cb.load(k_var), cb.const_u32(1U)),
            )
          },
          break_if=end_k,
        )
      },
    )
    fb.return_void()
  })
  mb.finish()
}
