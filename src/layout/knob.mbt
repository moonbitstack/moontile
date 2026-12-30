// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Unified error type across layout algebra, symbolic dimensions, SMT
/// verification, kernel specifications, simulation, and execution backends.
pub(all) suberror Refused {
  RankMismatch(want~ : Int32, got~ : Int32)
  IndexOutOfRange(index~ : Int32, size~ : Int32)
  NotDivisible(tile~ : Int32, size~ : Int32)
  EmptyLayout
  UnknownParam(name~ : String)
  SmtError(reason~ : String)
  InvalidSpec(String)
  UnsupportedOp(String)
  BackendFailure(String)
  OutOfBounds(String)
  RaceDetected(String)
  BarrierDeadlock(String)
}

///|
/// One line naming what was refused.
pub fn Refused::message(self : Refused) -> String {
  match self {
    RankMismatch(want~, got~) =>
      "a coordinate of " +
      got.to_string() +
      " entries for " +
      want.to_string() +
      " modes"
    IndexOutOfRange(index~, size~) =>
      "index " +
      index.to_string() +
      " is outside a layout of " +
      size.to_string()
    NotDivisible(tile~, size~) =>
      "a size of " +
      size.to_string() +
      " does not split into tiles of " +
      tile.to_string()
    EmptyLayout => "the layout has no modes"
    UnknownParam(name~) => "unknown symbolic dimension parameter: " + name
    SmtError(reason~) => "SMT verification failed: " + reason
    InvalidSpec(msg) => "invalid spec: " + msg
    UnsupportedOp(msg) => "unsupported op: " + msg
    BackendFailure(msg) => "backend failure: " + msg
    OutOfBounds(msg) => "out of bounds: " + msg
    RaceDetected(msg) => "race detected: " + msg
    BarrierDeadlock(msg) => "barrier deadlock: " + msg
  }
}

///|
/// Classify `Refused` errors for `@moonward` retry/breaker policies.
pub impl @moonward.ErrorClassified for Refused with fn error_class(self) {
  match self {
    BackendFailure(_) => @moonward.ErrorClass::Broken
    OutOfBounds(_) | NotDivisible(..) => @moonward.ErrorClass::Exceeded
    _ => @moonward.ErrorClass::Refused
  }
}

///|
/// Show formatting for `Refused`.
pub impl Show for Refused with fn output(self, logger) {
  logger.write_string(self.message())
}

///|
/// Unified compiler, simulator, and autotuner configuration merged via
/// `@moonknob` (`Preset < Config < Flat`).
#derive(Eq, @debug.Debug)
pub(all) struct TileConfig {
  /// Maximum pipeline stages considered for `Staged` kernels.
  max_stages : Int32
  /// Shared-memory bank count used by conflict verification and simulation.
  banks : Int32
  /// Enable WebGPU `subgroups` lowering when available.
  use_subgroups : Bool
  /// Enable Cooperative Matrix tensor-core lowering when available.
  use_coop_matrix : Bool
  /// Subgroup width hint (16, 32, or 64) for two-stage reductions.
  subgroup_size : Int32
  /// Enable shared-memory data-race checking in simulation.
  check_races : Bool
  /// Enable bounds checking in simulation.
  check_bounds : Bool
  /// Maximum shared-memory bytes allowed per workgroup during autotune pruning.
  max_shared_bytes : Int32
  /// Maximum invocations per workgroup allowed during autotune pruning.
  max_workgroup_size : Int32
  /// Number of trials per autotune candidate.
  tune_trials : Int32
}

///|
/// Default `TileConfig` preset suitable for portable CI and desktop GPUs.
pub fn TileConfig::default() -> TileConfig {
  {
    max_stages: 3,
    banks: 32,
    use_subgroups: true,
    use_coop_matrix: true,
    subgroup_size: 32,
    check_races: true,
    check_bounds: true,
    max_shared_bytes: 32768,
    max_workgroup_size: 256,
    tune_trials: 2,
  }
}

///|
/// Construct a `TileConfig` overriding selected fields on top of defaults.
pub fn TileConfig::new(
  max_stages~ : Int32 = 3,
  banks~ : Int32 = 32,
  use_subgroups~ : Bool = true,
  use_coop_matrix~ : Bool = true,
  subgroup_size~ : Int32 = 32,
  check_races~ : Bool = true,
  check_bounds~ : Bool = true,
  max_shared_bytes~ : Int32 = 32768,
  max_workgroup_size~ : Int32 = 256,
  tune_trials~ : Int32 = 2,
) -> TileConfig {
  {
    max_stages,
    banks,
    use_subgroups,
    use_coop_matrix,
    subgroup_size,
    check_races,
    check_bounds,
    max_shared_bytes,
    max_workgroup_size,
    tune_trials,
  }
}

///|
/// Three-layer `@moonknob` resolution (`Preset < config < flat overrides`).
pub fn TileConfig::resolve(
  config? : TileConfig,
  max_stages? : Int32,
  banks? : Int32,
  use_subgroups? : Bool,
  use_coop_matrix? : Bool,
  subgroup_size? : Int32,
  check_races? : Bool,
  check_bounds? : Bool,
  max_shared_bytes? : Int32,
  max_workgroup_size? : Int32,
  tune_trials? : Int32,
  wins~ : @moonknob.Wins = @moonknob.Wins::default(),
) -> TileConfig {
  let m = @moonknob.Merge::new(wins)
  let base = TileConfig::default()
  let mid = match config {
    Some(c) => m.combine(base, c)
    None => base
  }
  {
    max_stages: m.pick("max_stages", mid.max_stages, max_stages),
    banks: m.pick("banks", mid.banks, banks),
    use_subgroups: m.pick("use_subgroups", mid.use_subgroups, use_subgroups),
    use_coop_matrix: m.pick(
      "use_coop_matrix",
      mid.use_coop_matrix,
      use_coop_matrix,
    ),
    subgroup_size: m.pick("subgroup_size", mid.subgroup_size, subgroup_size),
    check_races: m.pick("check_races", mid.check_races, check_races),
    check_bounds: m.pick("check_bounds", mid.check_bounds, check_bounds),
    max_shared_bytes: m.pick(
      "max_shared_bytes",
      mid.max_shared_bytes,
      max_shared_bytes,
    ),
    max_workgroup_size: m.pick(
      "max_workgroup_size",
      mid.max_workgroup_size,
      max_workgroup_size,
    ),
    tune_trials: m.pick("tune_trials", mid.tune_trials, tune_trials),
  }
}

///|
/// `@moonknob.Mergeable` implementation for `TileConfig`.
pub impl @moonknob.Mergeable for TileConfig with fn merge_into(
  base,
  over,
  m,
  prefix,
) {
  let d = TileConfig::default()
  let k = fn(name : String) { @moonknob.Merge::scoped_name(prefix, name) }
  let pick_i = fn(name : String, b : Int32, o : Int32, def : Int32) {
    if o == def {
      b
    } else {
      m.pick(k(name), b, Some(o))
    }
  }
  let pick_b = fn(name : String, b : Bool, o : Bool, def : Bool) {
    if o == def {
      b
    } else {
      m.pick(k(name), b, Some(o))
    }
  }
  {
    max_stages: pick_i(
      "max_stages",
      base.max_stages,
      over.max_stages,
      d.max_stages,
    ),
    banks: pick_i("banks", base.banks, over.banks, d.banks),
    use_subgroups: pick_b(
      "use_subgroups",
      base.use_subgroups,
      over.use_subgroups,
      d.use_subgroups,
    ),
    use_coop_matrix: pick_b(
      "use_coop_matrix",
      base.use_coop_matrix,
      over.use_coop_matrix,
      d.use_coop_matrix,
    ),
    subgroup_size: pick_i(
      "subgroup_size",
      base.subgroup_size,
      over.subgroup_size,
      d.subgroup_size,
    ),
    check_races: pick_b(
      "check_races",
      base.check_races,
      over.check_races,
      d.check_races,
    ),
    check_bounds: pick_b(
      "check_bounds",
      base.check_bounds,
      over.check_bounds,
      d.check_bounds,
    ),
    max_shared_bytes: pick_i(
      "max_shared_bytes",
      base.max_shared_bytes,
      over.max_shared_bytes,
      d.max_shared_bytes,
    ),
    max_workgroup_size: pick_i(
      "max_workgroup_size",
      base.max_workgroup_size,
      over.max_workgroup_size,
      d.max_workgroup_size,
    ),
    tune_trials: pick_i(
      "tune_trials",
      base.tune_trials,
      over.tune_trials,
      d.tune_trials,
    ),
  }
}
