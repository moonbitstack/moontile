// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn main {
  try {
    let tile = @moontile.compact([4, 8])
    let bij = @moontile.verify_bijective(tile)
    let conflict_free = @moontile.verify_bank_conflict_free(
      @moontile.Cube::new(@moontile.mode(size=32, stride=1)),
    )
    let arr = @moontile.Arrange::from_shape([4, 4]).tile([2, 2])
    let (off, ok) = arr.resolve([1, 1, 0, 1])
    println(
      "bijective=\{bij} bank_conflict_free=\{conflict_free} off=\{off} ok=\{ok}",
    )
  } catch {
    err => println("error: " + err.message())
  }
}
