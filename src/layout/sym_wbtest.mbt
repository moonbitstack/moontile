// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "SymDim::simplify uses moonstl egraph to reduce identities and zeros" {
  let expr = SymDim::Add(
    SymDim::Mul(SymDim::Param("M"), SymDim::Const(1)),
    SymDim::Mul(SymDim::Param("N"), SymDim::Const(0)),
  )
  assert_eq(expr.simplify(), SymDim::Param("M"))

  let cdiv = SymDim::CeilDiv(
    SymDim::Add(SymDim::Const(0), SymDim::Param("K")),
    SymDim::Const(1),
  )
  assert_eq(cdiv.simplify(), SymDim::Param("K"))

  let folded = SymDim::CeilDiv(
    SymDim::Add(SymDim::Const(10), SymDim::Const(5)),
    SymDim::Const(4),
  )
  assert_eq(folded.simplify(), SymDim::Const(4))

  let env : Map[String, Int32] = Map([("M", 64), ("N", 32), ("K", 16)])
  assert_eq(expr.eval(env), expr.simplify().eval(env))
  assert_eq(cdiv.eval(env), cdiv.simplify().eval(env))
}
