// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Arrange tile, permute, and to_layout match row-major offsets" {
  let arr = @arrange.Arrange::from_shape([4, 6]).tile([2, 3])
  assert_eq(arr.shape(), [2, 2, 2, 3])
  assert_eq(arr.size(), 24)
  // Tile (1, 0), inner (1, 2) -> base (2+1, 0+2) = (3, 2) -> 3*6 + 2 = 20
  assert_eq(arr.resolve([1, 1, 0, 2]), (20, true))
  let layout = arr.to_layout().unwrap()
  assert_eq(layout.offset([1, 1, 0, 2]), 20)

  let transposed = @arrange.Arrange::from_shape([3, 4]).permute([1, 0])
  assert_eq(transposed.shape(), [4, 3])
  assert_eq(transposed.resolve([2, 1]), (6, true))
}

///|
test "Arrange pad and slide handle Conv2d windows with boundary masks" {
  let arr = @arrange.Arrange::from_shape([3, 3])
    .pad(before=[1, 1], after=[1, 1], mode=@arrange.PadMode::Zero)
    .slide(window=[3, 3], stride=[1, 1], dilation=[1, 1])
  assert_eq(arr.shape(), [3, 3, 3, 3])
  // Out-of-bounds top-left corner of window (0, 0)
  let (off0, ok0) = arr.resolve([0, 0, 0, 0])
  assert_eq((off0, ok0), (0, false))
  // Center of window (0, 0) maps to base (0, 0) -> offset 0, valid
  assert_eq(arr.resolve([0, 1, 0, 1]), (0, true))

  let clamped = @arrange.Arrange::from_shape([2, 2]).pad(
    before=[1, 0],
    after=[0, 1],
    mode=@arrange.PadMode::Clamp,
  )
  assert_eq(clamped.resolve([0, 2]), (1, true))

  let expanded = @arrange.Arrange::from_shape([1, 4]).expand(axis=0, factor=3)
  assert_eq(expanded.resolve([2, 3]), (3, true))
  assert_eq(expanded.to_layout().unwrap().offset([2, 3]), 3)
}
