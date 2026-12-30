// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Typed `@moonnaga/build` AST generator for row-wise associative prefix scan
/// supporting `Add`, `Mul`, `Max`, `Min`, and affine recurrence pairs `(a, b)`.
fn build_assoc_scan_module(
  rows : Int32,
  cols : Int32,
  scan_op : @kernel.ScanOp,
  wg_x : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let u32_ty = mb.ty_u32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let is_affine = match scan_op {
    Affine => true
    _ => false
  }
  let buf_a = mb.add_storage_buffer(
    if is_affine {
      "buf_a"
    } else {
      "buf_x"
    },
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_b = if is_affine {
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
    binding=if is_affine { 2 } else { 1 },
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  let init_val = match scan_op {
    Add | Affine => 0.0F
    Mul => 1.0F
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
        let acc = b.local_var("acc", f32_ty, init=b.const_f32(init_val))
        let ci = b.local_var("c", u32_ty, init=b.const_u32(0U))
        let end_c = b.binary(@moonnaga.GreaterEqual, b.load(ci), c_u)
        b.loop_body(
          fn(lb) {
            let c = lb.load(ci)
            lb.if_then(lb.binary(@moonnaga.Less, c, c_u), fn(ib) {
              let idx = ib.binary(@moonnaga.Add, base, c)
              let av = ib.load(ib.access(ib.global_ptr(buf_a), idx))
              let cur = ib.load(acc)
              let next = match (scan_op, buf_b) {
                (Add, _) => ib.binary(@moonnaga.Add, cur, av)
                (Mul, _) => ib.binary(@moonnaga.Multiply, cur, av)
                (Max, _) => ib.math(@moonnaga.Max, cur, arg1=av)
                (Min, _) => ib.math(@moonnaga.Min, cur, arg1=av)
                (Affine, Some(bb)) => {
                  let bv = ib.load(ib.access(ib.global_ptr(bb), idx))
                  ib.binary(
                    @moonnaga.Add,
                    ib.binary(@moonnaga.Multiply, av, cur),
                    bv,
                  )
                }
                (Affine, None) => cur
              }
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

///|
/// Typed `@moonnaga/build` AST generator for chunked `Mamba-2` SSD state-space
/// linear recurrence scan over inputs `a` (decay) and `bx` (`B * x`).
fn build_chunk_ssm_module(
  seq_len : Int32,
  state_dim : Int32,
  wg_x : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let u32_ty = mb.ty_u32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_a = mb.add_storage_buffer(
    "buf_a",
    group=0,
    binding=0,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_bx = mb.add_storage_buffer(
    "buf_bx",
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
    let d = fb.access_index(gid, 0)
    let sd_u = fb.const_u32(state_dim.reinterpret_as_uint())
    let sl_u = fb.const_u32(seq_len.reinterpret_as_uint())
    fb.if_then(fb.binary(@moonnaga.Less, d, sd_u), fn(b) {
      let state = b.local_var("state", f32_ty, init=b.const_f32(0.0F))
      let ti = b.local_var("t", u32_ty, init=b.const_u32(0U))
      let end_t = b.binary(@moonnaga.GreaterEqual, b.load(ti), sl_u)
      b.loop_body(
        fn(lb) {
          let t = lb.load(ti)
          lb.if_then(lb.binary(@moonnaga.Less, t, sl_u), fn(ib) {
            let idx = ib.binary(
              @moonnaga.Add,
              ib.binary(@moonnaga.Multiply, t, sd_u),
              d,
            )
            let at = ib.load(ib.access(ib.global_ptr(buf_a), idx))
            let bxt = ib.load(ib.access(ib.global_ptr(buf_bx), idx))
            let next = ib.binary(
              @moonnaga.Add,
              ib.binary(@moonnaga.Multiply, at, ib.load(state)),
              bxt,
            )
            ib.store(state, next)
            ib.store(ib.access(ib.global_ptr(buf_out), idx), next)
          })
        },
        continuing_fn=fn(cb) {
          cb.store(ti, cb.binary(@moonnaga.Add, cb.load(ti), cb.const_u32(1U)))
        },
        break_if=end_t,
      )
    })
    fb.return_void()
  })
  mb.finish()
}
