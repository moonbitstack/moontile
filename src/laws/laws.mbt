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

///|
/// Modular bank-stride shift involution law: shifting and unshifting mod `banks`
/// returns the original bank index.
pub fn swizzle_shift_roundtrip(
  bank : Int32,
  shift : Int32,
  banks : Int32,
) -> Int32 where {
  proof_require: banks >= 1 &&
  bank >= 0 &&
  bank < banks &&
  shift >= 0 &&
  shift < banks,
  proof_ensure: res => res == bank,
} {
  let shifted = (bank + shift) % banks
  (shifted - shift + banks) % banks
}

///|
/// Distinct lanes shifted by the same row bias remain in distinct banks.
pub fn swizzle_bank_disjoint(
  lane_a : Int32,
  lane_b : Int32,
  shift : Int32,
  banks : Int32,
) -> Bool where {
  proof_require: banks >= 2 &&
  lane_a >= 0 &&
  lane_a < banks &&
  lane_b >= 0 &&
  lane_b < banks &&
  lane_a != lane_b &&
  shift >= 0 &&
  shift < banks,
  proof_ensure: res => res,
} {
  (lane_a + shift) % banks != (lane_b + shift) % banks
}

///|
/// Double/multi-buffer producer slot is always distinct from consumer slot.
pub fn ring_producer_consumer_disjoint(
  consumer : Int32,
  stages : Int32,
) -> Bool where {
  proof_require: consumer >= 0 && stages >= 2 && consumer < stages,
  proof_ensure: res => res,
} {
  let producer = if consumer + 1 >= stages { 0 } else { consumer + 1 }
  producer != consumer
}

///|
/// 2D block pointer coordinate guard ensures offset lies inside `[0, limit)`.
pub fn block_ptr_in_bounds(
  offset : Int32,
  local_idx : Int32,
  limit : Int32,
) -> Bool where {
  proof_require: offset >= 0 && local_idx >= 0 && limit >= 1,
  proof_ensure: res => {
    res == (offset + local_idx >= 0 && offset + local_idx < limit)
  },
} {
  let g = offset + local_idx
  g >= 0 && g < limit
}

///|
/// Two-stage subgroup reduction covers every thread in the workgroup.
pub fn subgroup_grid_covers_workgroup(
  workgroup : Int32,
  subgroup_size : Int32,
) -> Int32 where {
  proof_require: workgroup >= 1 && subgroup_size >= 1 && subgroup_size <= 64,
  proof_ensure: res => res >= 1 && res * subgroup_size >= workgroup,
} {
  (workgroup + subgroup_size - 1) / subgroup_size
}

///|
/// Paged-KV physical offset stays inside `[0, total_pages * 16)`.
pub fn paged_kv_phys_offset_bounded(
  phys_page : Int32,
  in_page_off : Int32,
  total_pages : Int32,
) -> Int32 where {
  proof_require: total_pages >= 1 &&
  phys_page >= 0 &&
  phys_page < total_pages &&
  in_page_off >= 0 &&
  in_page_off < 16,
  proof_ensure: res => res >= 0 && res < total_pages * 16,
} {
  phys_page * 16 + in_page_off
}

///|
/// Online FlashAttention normalizer remains strictly positive after clamping.
pub fn flash_online_norm_positive(
  l_i : Int32,
) -> Int32 where {
  proof_ensure: res => res >= 1,
} {
  if l_i <= 0 {
    1
  } else {
    l_i
  }
}

///|
/// Ceiling division covers `n` items with blocks of size `b`.
pub fn ceil_div_covers(
  n : Int32,
  b : Int32,
) -> Int32 where {
  proof_require: n >= 1 && b >= 1,
  proof_ensure: res => res >= 1 && res * b >= n,
} {
  (n + b - 1) / b
}

///|
/// SSM chunk end index never exceeds total sequence length.
pub fn ssm_chunk_end_bounded(
  chunk_start : Int32,
  chunk_size : Int32,
  seq_len : Int32,
) -> Int32 where {
  proof_require: chunk_start >= 0 && chunk_size >= 1 && seq_len >= chunk_start,
  proof_ensure: res => res >= chunk_start && res <= seq_len,
} {
  if chunk_start + chunk_size <= seq_len {
    chunk_start + chunk_size
  } else {
    seq_len
  }
}

///|
/// Shared-memory bank index lies strictly inside `[0, banks)`.
pub fn bank_index_range(
  addr : Int32,
  banks : Int32,
) -> Int32 where {
  proof_require: addr >= 0 && banks >= 1,
  proof_ensure: res => res >= 0 && res < banks,
} {
  addr % banks
}
