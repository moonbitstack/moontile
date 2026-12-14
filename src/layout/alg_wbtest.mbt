///|
test "cute algebra: compose, complement, divide, product, inv, swizzle, Cube" {
  let a = compact([4, 8])
  let b = mode(size=2, stride=1)
  let comp = compose(a, b)
  assert_eq(comp.size(), 2)
  let c = complement(b, cotarget=8)
  assert_eq(c.size(), 4)
  let (t, r) = zipped_divide(a, mode(size=2, stride=1))
  assert_eq(t.size(), 2)
  assert_eq(r.size(), 16)
  let prod = logical_product(mode(size=4, stride=1), mode(size=3, stride=1))
  assert_eq(prod.size(), 12)
  let rinv = right_inv(a)
  assert_eq(rinv.length(), a.cosize())
  let linv = left_inv(a)
  assert_eq(linv.length(), 32)
  let sw = Swizzle::new(2, 0, 2)
  let cube = Cube::new(a, swizzle=Some(sw))
  assert_eq(cube.offset([0, 0]), 0)
}

///|
test "SymDim evaluates parametric tile expressions" {
  let expr = CeilDiv(Add(Param("M"), Const(1)), Const(4))
  let env = Map([("M", 10)])
  assert_eq(expr.eval(env), 3)
  let bad : Result[Int32, Refused] = Ok(Param("N").eval(env)) catch {
    err => Err(err)
  }
  assert_true(bad is Err(UnknownParam(name="N")))
}

///|
test "SMT verifies bijectivity and bank conflicts" {
  let bij = compact([4, 8])
  assert_true(verify_bijective(bij))

  // Broadcast stride-0 mode is not bijective.
  let bcast = Tuple([Mode(4, 1), Mode(2, 0)])
  assert_false(verify_bijective(bcast))

  // Stride-1 contiguous 32 lanes are bank-conflict-free across 32 banks.
  assert_true(verify_bank_conflict_free(Cube::new(Mode(32, 1))))

  // Stride-32 lanes all hit bank 0 -> conflict!
  assert_false(verify_bank_conflict_free(Cube::new(Mode(32, 32))))
}
