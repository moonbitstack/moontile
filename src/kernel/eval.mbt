// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn eval_stmts(
  stmts : Array[TileStmt],
  br : Int32,
  bc : Int32,
  inputs : Array[Array[Double]],
  out : Array[Double],
  ptrs : Map[Int32, BlockPtr],
  regs : Map[Int32, Array[Double]],
) -> Unit raise Refused {
  let tile_len = br * bc
  for stmt in stmts {
    match stmt {
      MakeBlockPtr(id~, ptr~) => ptrs[id] = ptr
      AdvancePtr(ptr_id~, dr~, dc~) =>
        match ptrs.get(ptr_id) {
          Some(p) => ptrs[ptr_id] = advance(p, dr, dc)
          None => raise Refused::InvalidSpec("unknown block ptr \{ptr_id}")
        }
      Load(dst~, ptr_id~, other~) =>
        match ptrs.get(ptr_id) {
          Some(p) => {
            if p.buffer < 0 || p.buffer >= inputs.length() {
              raise Refused::OutOfBounds("load buffer \{p.buffer} missing")
            }
            let src = inputs[p.buffer]
            let buf = Array::make(p.block_shape.0 * p.block_shape.1, other)
            for r in 0..<p.block_shape.0 {
              let gr = p.offsets.0 + r
              for c in 0..<p.block_shape.1 {
                let gc = p.offsets.1 + c
                if gr >= 0 && gr < p.shape.0 && gc >= 0 && gc < p.shape.1 {
                  let off = gr * p.strides.0 + gc * p.strides.1
                  if off >= 0 && off < src.length() {
                    buf[r * p.block_shape.1 + c] = src[off]
                  }
                }
              }
            }
            regs[dst] = buf
          }
          None => raise Refused::InvalidSpec("unknown block ptr \{ptr_id}")
        }
      Store(ptr_id~, src~) =>
        match (ptrs.get(ptr_id), regs.get(src)) {
          (Some(p), Some(vals)) =>
            for r in 0..<p.block_shape.0 {
              let gr = p.offsets.0 + r
              for c in 0..<p.block_shape.1 {
                let gc = p.offsets.1 + c
                if gr >= 0 && gr < p.shape.0 && gc >= 0 && gc < p.shape.1 {
                  let off = gr * p.strides.0 + gc * p.strides.1
                  if off >= 0 && off < out.length() {
                    out[off] = vals[r * p.block_shape.1 + c]
                  }
                }
              }
            }
          _ =>
            raise Refused::InvalidSpec(
              "store missing ptr \{ptr_id} or reg \{src}",
            )
        }
      Dot(dst~, lhs~, rhs~, acc~) =>
        match (regs.get(lhs), regs.get(rhs)) {
          (Some(a), Some(b)) => {
            let res = match regs.get(acc) {
              Some(prev) => prev.copy()
              None => Array::make(tile_len, 0.0)
            }
            for i in 0..<br {
              for j in 0..<bc {
                let mut sum = res[i * bc + j]
                for k in 0..<bc {
                  if i * bc + k < a.length() && k * bc + j < b.length() {
                    sum = sum + a[i * bc + k] * b[k * bc + j]
                  }
                }
                if i * bc + j < res.length() {
                  res[i * bc + j] = sum
                }
              }
            }
            regs[dst] = res
          }
          _ => raise Refused::InvalidSpec("dot missing lhs/rhs register")
        }
      Elem(dst~, op~, lhs~, rhs~) =>
        match regs.get(lhs) {
          Some(a) => {
            let b = regs.get(rhs)
            let res = Array::make(a.length(), 0.0)
            for i in 0..<a.length() {
              let av = a[i]
              let bv = match b {
                Some(arr) => if i < arr.length() { arr[i] } else { av }
                None => av
              }
              res[i] = match op {
                Add => av + bv
                Sub => av - bv
                Mul => av * bv
                Div => if bv == 0.0 { 0.0 } else { av / bv }
                Relu => if av > 0.0 { av } else { 0.0 }
                Scale(s) => av * s
                Fma(s, bias) => av * s + bias
              }
            }
            regs[dst] = res
          }
          None => raise Refused::InvalidSpec("elem missing lhs reg \{lhs}")
        }
      Where(dst~, cond~, a~, b~) =>
        match (regs.get(cond), regs.get(a), regs.get(b)) {
          (Some(c), Some(av), Some(bv)) => {
            let res = Array::make(c.length(), 0.0)
            for i in 0..<c.length() {
              res[i] = if c[i] > 0.0 { av[i] } else { bv[i] }
            }
            regs[dst] = res
          }
          _ => raise Refused::InvalidSpec("where missing operand register")
        }
      Reduce(dst~, src~, kind~, axis~) =>
        match regs.get(src) {
          Some(a) => {
            ignore(axis)
            let res = Array::make(a.length(), 0.0)
            for r in 0..<br {
              let mut acc = match kind {
                Sum => 0.0
                Max => -1.0e30
                Min => 1.0e30
              }
              for c in 0..<bc {
                let idx = r * bc + c
                if idx < a.length() {
                  let v = a[idx]
                  acc = match kind {
                    Sum => acc + v
                    Max => if v > acc { v } else { acc }
                    Min => if v < acc { v } else { acc }
                  }
                }
              }
              for c in 0..<bc {
                let idx = r * bc + c
                if idx < res.length() {
                  res[idx] = acc
                }
              }
            }
            regs[dst] = res
          }
          None => raise Refused::InvalidSpec("reduce missing src reg \{src}")
        }
      ScfFor(trips~, num_stages=_, body~) =>
        for _ in 0..<trips {
          eval_stmts(body, br, bc, inputs, out, ptrs, regs)
        }
    }
  }
}

///|
/// Execute a `TileProgram` deterministically against flat double input buffers.
/// Shared reference semantics used by `SimBackend`, `CpuBackend`, and tests.
pub fn eval_program(
  prog : TileProgram,
  inputs : Array[Array[Double]],
) -> Array[Double] raise Refused {
  let out = Array::make(prog.out_len, 0.0)
  let ptrs : Map[Int32, BlockPtr] = Map([])
  let regs : Map[Int32, Array[Double]] = Map([])
  eval_stmts(prog.stmts, prog.block.0, prog.block.1, inputs, out, ptrs, regs)
  out
}
