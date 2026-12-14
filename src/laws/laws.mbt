// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Exclusive end offset of a tile span within `total` elements.
pub fn tile_span_end(
  offset : Int32,
  span : Int32,
  total : Int32,
) -> Int32 where {
  proof_require: offset >= 0 &&
  span >= 0 &&
  total >= offset &&
  span <= total - offset,
  proof_ensure: res => res >= offset && res <= total,
} {
  offset + span
}

///|
/// Padded axis length from `before`, `inner`, and `after` extents.
pub fn padded_size(
  before : Int32,
  inner : Int32,
  after : Int32,
) -> Int32 where {
  proof_require: before >= 0 && inner >= 1 && after >= 0,
  proof_ensure: res => res >= inner && res >= 1,
} {
  before + inner + after
}

///|
/// Next slot index in a double/multi-buffered pipeline stage ring.
pub fn stage_ring_slot(
  slot : Int32,
  stages : Int32,
) -> Int32 where {
  proof_require: slot >= 0 && stages > 0 && slot < stages,
  proof_ensure: res => res >= 0 && res < stages,
} {
  if slot + 1 >= stages {
    0
  } else {
    slot + 1
  }
}

///|
/// Clamp a requested workgroup size into `[1, max_wg]`.
pub fn clamp_workgroup_size(
  req : Int32,
  max_wg : Int32,
) -> Int32 where {
  proof_require: max_wg >= 1,
  proof_ensure: res => res >= 1 && res <= max_wg,
} {
  if req < 1 {
    1
  } else if req > max_wg {
    max_wg
  } else {
    req
  }
}
