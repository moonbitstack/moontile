// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for deterministic tile simulation and hazard checking.
#derive(Eq, @debug.Debug)
pub(all) struct SimConfig {
  check_races : Bool
  check_bounds : Bool
  track_bank_conflicts : Bool
  banks : Int32
  subgroup_size : Int32
}

///|
/// Default simulator configuration with bounds, race, and 32-bank conflict
/// tracking enabled.
pub fn SimConfig::default() -> SimConfig {
  {
    check_races: true,
    check_bounds: true,
    track_bank_conflicts: true,
    banks: 32,
    subgroup_size: 32,
  }
}

///|
/// Construct a `SimConfig` from a unified `@kernel.TileConfig`.
pub fn SimConfig::from_tile_config(cfg : @kernel.TileConfig) -> SimConfig {
  {
    check_races: cfg.check_races,
    check_bounds: cfg.check_bounds,
    track_bank_conflicts: true,
    banks: if cfg.banks <= 0 {
      32
    } else {
      cfg.banks
    },
    subgroup_size: if cfg.subgroup_size <= 0 {
      32
    } else {
      cfg.subgroup_size
    },
  }
}

///|
/// Execution trace produced by `SimBackend::run_traced`.
#derive(Eq, @debug.Debug)
pub(all) struct SimTrace {
  workgroups_run : Int32
  barriers_hit : Int32
  subgroup_barriers : Int32
  shared_reads : Int32
  shared_writes : Int32
  max_shared_used : Int32
  /// Total shared-memory bank conflict serialization events detected across waves.
  bank_conflicts : Int32
}
