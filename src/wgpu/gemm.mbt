// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Typed `@moonnaga/build` AST generator for GEMM (arbitrary `k`) with optional
/// `Staged` `var<workgroup>` shared-memory tiling, `workgroupBarrier()`, and
/// XOR `Swizzle` addressing.
fn build_gemm_module(
  m : Int32,
  n : Int32,
  k : Int32,
  wg_x : Int32,
  wg_y : Int32,
  tier : @kernel.KernelTier,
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
  let is_staged = match tier {
    Staged(..) => true
    _ => false
  }
  let swizzle_opt = match tier {
    Staged(swizzle~, ..) => swizzle
    _ => None
  }
  let tile_k = if k < 16 { if k < 1 { 1 } else { k } } else { 16 }
  let smem_a = if is_staged {
    let arr_ty = mb.ty_array(f32_ty, count=wg_y * tile_k, stride=4)
    Some(mb.add_workgroup_var("tile_a", ty=arr_ty))
  } else {
    None
  }
  mb.add_compute_entry("main", (wg_x, wg_y, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let col = fb.access_index(gid, 0)
    let row = fb.access_index(gid, 1)
    let m_u = fb.const_u32(m.reinterpret_as_uint())
    let n_u = fb.const_u32(n.reinterpret_as_uint())
    let k_u = fb.const_u32(k.reinterpret_as_uint())
    let row_off = fb.binary(@moonnaga.Multiply, row, k_u)
    let cond = fb.binary(
      @moonnaga.LogicalAnd,
      fb.binary(@moonnaga.Less, row, m_u),
      fb.binary(@moonnaga.Less, col, n_u),
    )
    match smem_a {
      Some(sa) => {
        fb.if_then(cond, fn(b) {
          let tid_y = b.binary(
            @moonnaga.Modulo,
            row,
            b.const_u32(wg_y.reinterpret_as_uint()),
          )
          let tid_x = b.binary(
            @moonnaga.Modulo,
            col,
            b.const_u32(wg_x.reinterpret_as_uint()),
          )
          let tk_u = b.const_u32(tile_k.reinterpret_as_uint())
          let raw_idx = b.binary(
            @moonnaga.Add,
            b.binary(@moonnaga.Multiply, tid_y, tk_u),
            tid_x,
          )
          let s_idx = match swizzle_opt {
            Some(sw) if sw.bits > 0 => {
              let mask = ((1 << sw.bits) - 1).reinterpret_as_uint()
              let shift = (sw.base + sw.shift).reinterpret_as_uint()
              let base_u = sw.base.reinterpret_as_uint()
              let hi = b.binary(
                @moonnaga.And,
                b.binary(@moonnaga.ShiftRight, raw_idx, b.const_u32(shift)),
                b.const_u32(mask),
              )
              let xor_mask = b.binary(
                @moonnaga.ShiftLeft,
                hi,
                b.const_u32(base_u),
              )
              b.binary(@moonnaga.ExclusiveOr, raw_idx, xor_mask)
            }
            _ => raw_idx
          }
          let smem_len = b.const_u32((wg_y * tile_k).reinterpret_as_uint())
          let s_ok = b.binary(@moonnaga.Less, s_idx, smem_len)
          b.if_then(
            b.binary(
              @moonnaga.LogicalAnd,
              b.binary(@moonnaga.Less, tid_x, tk_u),
              s_ok,
            ),
            fn(sb) {
              let g_idx = sb.binary(@moonnaga.Add, row_off, tid_x)
              sb.if_then(sb.binary(@moonnaga.Less, tid_x, k_u), fn(lb) {
                let v = lb.load(lb.access(lb.global_ptr(buf_a), g_idx))
                lb.store(lb.access(lb.global_ptr(sa), s_idx), v)
              })
            },
          )
        })
        fb.workgroup_barrier()
      }
      None => ()
    }
    if k <= 32 {
      fb.if_then(cond, fn(b) {
        let mut acc = b.const_f32(0.0F)
        for kk in 0..<k {
          let ku = b.const_u32(kk.reinterpret_as_uint())
          let a_idx = b.binary(@moonnaga.Add, row_off, ku)
          let b_idx = b.binary(
            @moonnaga.Add,
            b.binary(@moonnaga.Multiply, ku, n_u),
            col,
          )
          let av = b.load(b.access(b.global_ptr(buf_a), a_idx))
          let bv = b.load(b.access(b.global_ptr(buf_b), b_idx))
          acc = b.binary(
            @moonnaga.Add,
            acc,
            b.binary(@moonnaga.Multiply, av, bv),
          )
        }
        let c_idx = b.binary(
          @moonnaga.Add,
          b.binary(@moonnaga.Multiply, row, n_u),
          col,
        )
        b.store(b.access(b.global_ptr(buf_c), c_idx), acc)
      })
    } else {
      let acc = fb.local_var("acc", f32_ty, init=fb.const_f32(0.0F))
      fb.store(acc, fb.const_f32(0.0F))
      fb.if_then(cond, fn(b) {
        let ki = b.local_var("kk", u32_ty, init=b.const_u32(0U))
        let end_k = b.binary(@moonnaga.GreaterEqual, b.load(ki), k_u)
        b.loop_body(
          fn(lb) {
            let kk = lb.load(ki)
            lb.if_then(lb.binary(@moonnaga.Less, kk, k_u), fn(ib) {
              let a_idx = ib.binary(@moonnaga.Add, row_off, kk)
              let b_idx = ib.binary(
                @moonnaga.Add,
                ib.binary(@moonnaga.Multiply, kk, n_u),
                col,
              )
              let av = ib.load(ib.access(ib.global_ptr(buf_a), a_idx))
              let bv = ib.load(ib.access(ib.global_ptr(buf_b), b_idx))
              ib.store(
                acc,
                ib.binary(
                  @moonnaga.Add,
                  ib.load(acc),
                  ib.binary(@moonnaga.Multiply, av, bv),
                ),
              )
            })
          },
          continuing_fn=fn(cb) {
            cb.store(
              ki,
              cb.binary(@moonnaga.Add, cb.load(ki), cb.const_u32(1U)),
            )
          },
          break_if=end_k,
        )
        let c_idx = b.binary(
          @moonnaga.Add,
          b.binary(@moonnaga.Multiply, row, n_u),
          col,
        )
        b.store(b.access(b.global_ptr(buf_c), c_idx), b.load(acc))
      })
    }
    fb.return_void()
  })
  mb.finish()
}

///|
/// Typed `@moonnaga/build` AST generator for fused dequantization `MatMulQuant`.
fn build_matmul_quant_module(
  m : Int32,
  n : Int32,
  k : Int32,
  group_size : Int32,
  wg_x : Int32,
  wg_y : Int32,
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
  let buf_bq = mb.add_storage_buffer(
    "buf_bq",
    group=0,
    binding=1,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_sc = mb.add_storage_buffer(
    "buf_sc",
    group=0,
    binding=2,
    elem_ty=f32_ty,
    stride=4,
    read_only=true,
  )
  let buf_c = mb.add_storage_buffer(
    "buf_c",
    group=0,
    binding=3,
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  let gs = if group_size < 1 { 1 } else { group_size }
  mb.add_compute_entry("main", (wg_x, wg_y, 1), fn(fb) {
    let gid = fb.add_builtin_arg("gid", uvec3_ty, @moonnaga.GlobalInvocationId)
    let col = fb.access_index(gid, 0)
    let row = fb.access_index(gid, 1)
    let m_u = fb.const_u32(m.reinterpret_as_uint())
    let n_u = fb.const_u32(n.reinterpret_as_uint())
    let k_u = fb.const_u32(k.reinterpret_as_uint())
    let gs_u = fb.const_u32(gs.reinterpret_as_uint())
    let cond = fb.binary(
      @moonnaga.LogicalAnd,
      fb.binary(@moonnaga.Less, row, m_u),
      fb.binary(@moonnaga.Less, col, n_u),
    )
    fb.if_then(cond, fn(b) {
      let acc = b.local_var("acc", f32_ty, init=b.const_f32(0.0F))
      let row_off = b.binary(@moonnaga.Multiply, row, k_u)
      let ki = b.local_var("kk", u32_ty, init=b.const_u32(0U))
      let end_k = b.binary(@moonnaga.GreaterEqual, b.load(ki), k_u)
      b.loop_body(
        fn(lb) {
          let kk = lb.load(ki)
          lb.if_then(lb.binary(@moonnaga.Less, kk, k_u), fn(ib) {
            let b_idx = ib.binary(
              @moonnaga.Add,
              ib.binary(@moonnaga.Multiply, kk, n_u),
              col,
            )
            let wq = ib.load(ib.access(ib.global_ptr(buf_bq), b_idx))
            let sc = ib.load(
              ib.access(
                ib.global_ptr(buf_sc),
                ib.binary(@moonnaga.Divide, b_idx, gs_u),
              ),
            )
            let av = ib.load(
              ib.access(
                ib.global_ptr(buf_a),
                ib.binary(@moonnaga.Add, row_off, kk),
              ),
            )
            let prod = ib.binary(
              @moonnaga.Multiply,
              av,
              ib.binary(@moonnaga.Multiply, wq, sc),
            )
            ib.store(acc, ib.binary(@moonnaga.Add, ib.load(acc), prod))
          })
        },
        continuing_fn=fn(cb) {
          cb.store(ki, cb.binary(@moonnaga.Add, cb.load(ki), cb.const_u32(1U)))
        },
        break_if=end_k,
      )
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
