// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "moontile formal laws invariants" {
  assert_eq(@laws.tile_span_end(8, 16, 32), 24)
  assert_eq(@laws.padded_size(1, 5, 1), 7)
  assert_eq(@laws.stage_ring_slot(0, 2), 1)
  assert_eq(@laws.stage_ring_slot(1, 2), 0)
  assert_eq(@laws.clamp_workgroup_size(0, 256), 1)
  assert_eq(@laws.clamp_workgroup_size(512, 256), 256)
  assert_eq(@laws.clamp_workgroup_size(64, 256), 64)
}
