// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn lower_prog_stmts(
  b : @build.FunctionBuilder,
  f32_ty : @moonnaga.Handle,
  u32_ty : @moonnaga.Handle,
  idx : @moonnaga.Handle,
  buf_inputs : Array[@moonnaga.Handle],
  buf_out : @moonnaga.Handle,
  ptrs : Map[Int32, @kernel.BlockPtr],
  regs : Map[Int32, @moonnaga.Handle],
  stmts : Array[@kernel.TileStmt],
) -> Unit {
  for stmt in stmts {
    match stmt {
      MakeBlockPtr(id~, ptr~) => ptrs[id] = ptr
      AdvancePtr(ptr_id~, dr~, dc~) =>
        match ptrs.get(ptr_id) {
          Some(p) => ptrs[ptr_id] = @kernel.advance(p, dr, dc)
          None => ()
        }
      Load(dst~, ptr_id~, other~) => {
        let val = match ptrs.get(ptr_id) {
          Some(p) if p.buffer >= 0 && p.buffer < buf_inputs.length() => {
            let bi = buf_inputs[p.buffer]
            let off = p.offsets.0 * p.strides.0 + p.offsets.1 * p.strides.1
            let ptr_idx = if off == 0 {
              idx
            } else {
              b.binary(
                @moonnaga.Add,
                idx,
                b.const_u32(off.reinterpret_as_uint()),
              )
            }
            b.load(b.access(b.global_ptr(bi), ptr_idx))
          }
          _ => b.const_f32(Float::from_double(other))
        }
        let v = b.local_var("r\{dst}", f32_ty, init=val)
        regs[dst] = b.load(v)
      }
      Store(ptr_id~, src~) => {
        ignore(ptr_id)
        match regs.get(src) {
          Some(v) => b.store(b.access(b.global_ptr(buf_out), idx), v)
          None => ()
        }
      }
      Dot(dst~, lhs~, rhs~, acc~) => {
        let lv = match regs.get(lhs) {
          Some(v) => v
          None => b.const_f32(0.0F)
        }
        let rv = match regs.get(rhs) {
          Some(v) => v
          None => b.const_f32(0.0F)
        }
        let prod = b.binary(@moonnaga.Multiply, lv, rv)
        let res = match regs.get(acc) {
          Some(av) => b.binary(@moonnaga.Add, av, prod)
          None => prod
        }
        regs[dst] = res
      }
      Elem(dst~, op~, lhs~, rhs~) => {
        let lv = match regs.get(lhs) {
          Some(v) => v
          None => b.const_f32(0.0F)
        }
        let rv = regs.get(rhs)
        regs[dst] = build_elem_expr(b, op, lv, rv)
      }
      Where(dst~, cond~, a~, b=bt) => {
        let cv = match regs.get(cond) {
          Some(v) => b.binary(@moonnaga.Greater, v, b.const_f32(0.0F))
          None => b.const_bool(false)
        }
        let av = match regs.get(a) {
          Some(v) => v
          None => b.const_f32(0.0F)
        }
        let bv = match regs.get(bt) {
          Some(v) => v
          None => b.const_f32(0.0F)
        }
        regs[dst] = b.select(cv, av, bv)
      }
      Reduce(dst~, src~, ..) =>
        match regs.get(src) {
          Some(v) => regs[dst] = v
          None => regs[dst] = b.const_f32(0.0F)
        }
      ScfFor(trips~, num_stages=_, body~) => {
        let t_u = b.const_u32(trips.reinterpret_as_uint())
        let iv = b.local_var("it", u32_ty, init=b.const_u32(0U))
        let end_i = b.binary(@moonnaga.GreaterEqual, b.load(iv), t_u)
        b.loop_body(
          fn(lb) {
            lb.if_then(lb.binary(@moonnaga.Less, lb.load(iv), t_u), fn(ib) {
              lower_prog_stmts(
                ib, f32_ty, u32_ty, idx, buf_inputs, buf_out, ptrs, regs, body,
              )
            })
          },
          continuing_fn=fn(cb) {
            cb.store(
              iv,
              cb.binary(@moonnaga.Add, cb.load(iv), cb.const_u32(1U)),
            )
          },
          break_if=end_i,
        )
      }
    }
  }
}

///|
/// Lower a Triton-style `TileProgram` into a validated typed `@moonnaga.Module`.
fn build_program_module(
  prog : @kernel.TileProgram,
  wg_x : Int32,
) -> @moonnaga.Module {
  let mb = @build.ModuleBuilder::new()
  let f32_ty = mb.ty_f32()
  let u32_ty = mb.ty_u32()
  let uvec3_ty = mb.ty_vec(@moonnaga.Tri, @moonnaga.scalar_u32)
  let buf_inputs : Array[@moonnaga.Handle] = []
  let n_in = if prog.num_inputs < 0 { 0 } else { prog.num_inputs }
  for i in 0..<n_in {
    buf_inputs.push(
      mb.add_storage_buffer(
        "buf_in\{i}",
        group=0,
        binding=i,
        elem_ty=f32_ty,
        stride=4,
        read_only=true,
      ),
    )
  }
  let buf_out = mb.add_storage_buffer(
    "buf_out",
    group=0,
    binding=n_in,
    elem_ty=f32_ty,
    stride=4,
    read_only=false,
  )
  let out_len = if prog.out_len < 0 { 0 } else { prog.out_len }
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
        let ptrs : Map[Int32, @kernel.BlockPtr] = Map([])
        let regs : Map[Int32, @moonnaga.Handle] = Map([])
        lower_prog_stmts(
          b,
          f32_ty,
          u32_ty,
          idx,
          buf_inputs,
          buf_out,
          ptrs,
          regs,
          prog.stmts,
        )
      },
    )
    fb.return_void()
  })
  mb.finish()
}
