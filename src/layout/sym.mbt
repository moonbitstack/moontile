// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Symbolic dimension expression for parametric tile shapes.
pub(all) enum SymDim {
  Const(Int32)
  Param(String)
  Add(SymDim, SymDim)
  Mul(SymDim, SymDim)
  CeilDiv(SymDim, SymDim)
}

///|
/// Evaluate a symbolic dimension under concrete parameter bindings.
pub fn SymDim::eval(
  self : SymDim,
  env : Map[String, Int32],
) -> Int32 raise Refused {
  match self {
    Const(v) => v
    Param(name) =>
      match env.get(name) {
        Some(v) => v
        None => raise Refused::UnknownParam(name~)
      }
    Add(a, b) => a.eval(env) + b.eval(env)
    Mul(a, b) => a.eval(env) * b.eval(env)
    CeilDiv(a, b) => {
      let av = a.eval(env)
      let bv = b.eval(env)
      if bv <= 0 {
        raise Refused::NotDivisible(tile=bv, size=av)
      }
      if av <= 0 {
        0
      } else {
        (av + bv - 1) / bv
      }
    }
  }
}
