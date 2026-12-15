// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Symbolic dimension expression for parametric tile shapes.
#derive(Eq, @debug.Debug)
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

///|
#derive(Eq, Hash)
priv enum SymOp {
  SConst(Int32)
  SParam(String)
  SAdd
  SMul
  SCeilDiv
}

///|
fn sym_to_egraph(eg : @egraph.EGraph[SymOp], d : SymDim) -> @egraph.EClassId {
  match d {
    Const(v) => eg.add(@egraph.ENode::leaf(SConst(v)))
    Param(p) => eg.add(@egraph.ENode::leaf(SParam(p)))
    Add(a, b) => {
      let ca = sym_to_egraph(eg, a)
      let cb = sym_to_egraph(eg, b)
      eg.add(@egraph.ENode::new(SAdd, [ca, cb]))
    }
    Mul(a, b) => {
      let ca = sym_to_egraph(eg, a)
      let cb = sym_to_egraph(eg, b)
      eg.add(@egraph.ENode::new(SMul, [ca, cb]))
    }
    CeilDiv(a, b) => {
      let ca = sym_to_egraph(eg, a)
      let cb = sym_to_egraph(eg, b)
      eg.add(@egraph.ENode::new(SCeilDiv, [ca, cb]))
    }
  }
}

///|
fn egraph_to_sym(
  expr : @egraph.RecExpr[SymOp],
  id : @egraph.EClassId,
) -> SymDim {
  let node = expr.nodes()[id.id()]
  match node.op {
    SConst(v) => Const(v)
    SParam(p) => Param(p)
    SAdd =>
      Add(
        egraph_to_sym(expr, node.children[0]),
        egraph_to_sym(expr, node.children[1]),
      )
    SMul =>
      Mul(
        egraph_to_sym(expr, node.children[0]),
        egraph_to_sym(expr, node.children[1]),
      )
    SCeilDiv =>
      CeilDiv(
        egraph_to_sym(expr, node.children[0]),
        egraph_to_sym(expr, node.children[1]),
      )
  }
}

///|
fn fold_consts(d : SymDim) -> SymDim {
  match d {
    Const(_) | Param(_) => d
    Add(a, b) =>
      match (fold_consts(a), fold_consts(b)) {
        (Const(x), Const(y)) => Const(x + y)
        (fa, fb) => Add(fa, fb)
      }
    Mul(a, b) =>
      match (fold_consts(a), fold_consts(b)) {
        (Const(x), Const(y)) => Const(x * y)
        (fa, fb) => Mul(fa, fb)
      }
    CeilDiv(a, b) =>
      match (fold_consts(a), fold_consts(b)) {
        (Const(x), Const(y)) if y > 0 =>
          Const(if x <= 0 { 0 } else { (x + y - 1) / y })
        (fa, fb) => CeilDiv(fa, fb)
      }
  }
}

///|
/// Algebraically simplify a symbolic tile dimension using `moonstl/egraph`
/// equality saturation (`+ 0`, `* 1`, `* 0`, `ceil_div(_, 1)`, commutativity)
/// followed by constant folding.
pub fn SymDim::simplify(self : SymDim) -> SymDim {
  let folded = fold_consts(self)
  let eg : @egraph.EGraph[SymOp] = @egraph.EGraph::new()
  let root = sym_to_egraph(eg, folded)
  let x = @egraph.Pat::PVar(0)
  let y = @egraph.Pat::PVar(1)
  let z = @egraph.Pat::PApp(SConst(0), [])
  let one = @egraph.Pat::PApp(SConst(1), [])
  let rules : Array[@egraph.Rewrite[SymOp]] = [
    @egraph.Rewrite::new("add-0-r", @egraph.Pat::PApp(SAdd, [x, z]), x),
    @egraph.Rewrite::new("add-0-l", @egraph.Pat::PApp(SAdd, [z, x]), x),
    @egraph.Rewrite::new("mul-1-r", @egraph.Pat::PApp(SMul, [x, one]), x),
    @egraph.Rewrite::new("mul-1-l", @egraph.Pat::PApp(SMul, [one, x]), x),
    @egraph.Rewrite::new("mul-0-r", @egraph.Pat::PApp(SMul, [x, z]), z),
    @egraph.Rewrite::new("mul-0-l", @egraph.Pat::PApp(SMul, [z, x]), z),
    @egraph.Rewrite::new("cdiv-1", @egraph.Pat::PApp(SCeilDiv, [x, one]), x),
    @egraph.Rewrite::new(
      "add-comm",
      @egraph.Pat::PApp(SAdd, [x, y]),
      @egraph.Pat::PApp(SAdd, [y, x]),
    ),
    @egraph.Rewrite::new(
      "mul-comm",
      @egraph.Pat::PApp(SMul, [x, y]),
      @egraph.Pat::PApp(SMul, [y, x]),
    ),
  ]
  ignore(eg.saturate(rules[:], iter_limit=16, node_limit=512)) catch {
    _ => ()
  }
  let (_, best) = eg.extract(root, (_op, children) => {
    let mut c = 1L
    for child in children {
      c = c + child
    }
    c
  })
  match best.root() {
    Some(r) => fold_consts(egraph_to_sym(best, r))
    None => folded
  }
}
