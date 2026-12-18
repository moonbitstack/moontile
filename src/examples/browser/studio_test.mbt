// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "studio tile view resolves the 4x8 plate" {
  let out = @browser.studio(4, 8, 2, 4, "tile", true, 2, 7)
  assert_true(out.contains("\"ok\":true"))
  assert_true(out.contains("resolve([1,0,1,3]) = (23, true)"))
  assert_true(out.contains("\"shape\":\"4,8 → 2,2,2,4\""))
  assert_true(out.contains("workgroup_size(2, 4, 1)"))
}

///|
test "studio slide, pad, and swizzle report their own views" {
  let slid = @browser.studio(4, 8, 2, 4, "slide", true, 1, 1)
  assert_true(slid.contains("resolve([1,0,0,1]) = (9, true)"))
  assert_true(slid.contains("\"shape\":\"4,8 → 3,2,2,4\""))
  let padded = @browser.studio(4, 8, 2, 4, "pad", false, 0, 0)
  assert_true(padded.contains("resolve([0, 0]) = (0, false)"))
  assert_true(padded.contains("\"grid_rows\":6"))
  assert_true(padded.contains("\"grid_cols\":10"))
  let swizzled = @browser.studio(4, 8, 2, 4, "swizzle", true, 2, 7)
  assert_true(swizzled.contains("Swizzle(1, 1, 1).apply(23) = 21"))
  assert_true(swizzled.contains("\"bank_check\":true"))
}

///|
test "studio refuses tiles that do not divide the base shape" {
  let out = @browser.studio(5, 8, 2, 4, "tile", true, 0, 0)
  assert_true(out.contains("\"ok\":false"))
  assert_true(out.contains("divide the base shape"))
}
