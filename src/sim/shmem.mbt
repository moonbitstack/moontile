// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Simulated shared-memory region with epoch-based RAW/WAR/WAW race detection,
/// bounds checking, barrier phase tracking, and exact bank-conflict counting.
pub struct SharedMem {
  data : Array[Double]
  priv write_epoch : Array[Int32]
  priv read_epoch : Array[Int32]
  priv writer_tid : Array[Int32]
  priv reader_tid : Array[Int32]
  priv mut epoch : Int32
  priv bank_hits : Array[Int32]
  priv mut bank_group_epoch : Int32
  mut reads : Int32
  mut writes : Int32
  mut bank_conflicts : Int32
  mut subgroup_barriers : Int32
  config : SimConfig
}

///|
/// Allocate a zero-initialized simulated shared-memory buffer.
pub fn SharedMem::new(
  len : Int32,
  config~ : SimConfig = SimConfig::default(),
) -> SharedMem {
  let n = if len < 0 { 0 } else { len }
  let banks = if config.banks <= 0 { 32 } else { config.banks }
  {
    data: Array::make(n, 0.0),
    write_epoch: Array::make(n, -1),
    read_epoch: Array::make(n, -1),
    writer_tid: Array::make(n, -1),
    reader_tid: Array::make(n, -1),
    epoch: 0,
    bank_hits: Array::make(banks, 0),
    bank_group_epoch: 0,
    reads: 0,
    writes: 0,
    bank_conflicts: 0,
    subgroup_barriers: 0,
    config,
  }
}

///|
/// Record a single shared-memory bank access for exact conflict counting.
/// Returns the bank index accessed.
pub fn SharedMem::record_bank(self : SharedMem, idx : Int32) -> Int32 {
  let banks = if self.config.banks <= 0 { 32 } else { self.config.banks }
  let bank = (idx % banks + banks) % banks
  if self.config.track_bank_conflicts {
    let prev = self.bank_hits[bank]
    if prev > 0 {
      self.bank_conflicts = self.bank_conflicts + 1
    }
    self.bank_hits[bank] = prev + 1
  }
  bank
}

///|
/// Reset the per-wave bank hit histogram after a warp/subgroup transaction.
pub fn SharedMem::flush_bank_wave(self : SharedMem) -> Unit {
  for i in 0..<self.bank_hits.length() {
    self.bank_hits[i] = 0
  }
  self.bank_group_epoch = self.bank_group_epoch + 1
}

///|
/// Count exact bank conflicts for a batch of lane addresses in one wave.
pub fn SharedMem::count_wave_conflicts(
  self : SharedMem,
  addrs : ArrayView[Int32],
) -> Int32 {
  let banks = if self.config.banks <= 0 { 32 } else { self.config.banks }
  let hits = Array::make(banks, 0)
  let mut conflicts = 0
  for addr in addrs {
    let bank = (addr % banks + banks) % banks
    if hits[bank] > 0 {
      conflicts = conflicts + 1
    }
    hits[bank] = hits[bank] + 1
  }
  if self.config.track_bank_conflicts {
    self.bank_conflicts = self.bank_conflicts + conflicts
  }
  conflicts
}

///|
/// Read a shared-memory slot for `tid`, checking bounds and RAW write-read races.
pub fn SharedMem::read(
  self : SharedMem,
  tid : Int32,
  idx : Int32,
) -> Double raise @kernel.Refused {
  if idx < 0 || idx >= self.data.length() {
    if self.config.check_bounds {
      raise @kernel.Refused::OutOfBounds(
        "shared read at \{idx} outside [0, \{self.data.length()})",
      )
    }
    return 0.0
  }
  if self.config.check_races &&
    self.write_epoch[idx] == self.epoch &&
    self.writer_tid[idx] != tid {
    raise @kernel.Refused::RaceDetected(
      "read-after-write race at shared[\{idx}] between tid \{self.writer_tid[idx]} and \{tid}",
    )
  }
  self.read_epoch[idx] = self.epoch
  self.reader_tid[idx] = tid
  self.reads = self.reads + 1
  self.data[idx]
}

///|
/// Write a shared-memory slot for `tid`, checking bounds and WAW/WAR races.
pub fn SharedMem::write(
  self : SharedMem,
  tid : Int32,
  idx : Int32,
  val : Double,
) -> Unit raise @kernel.Refused {
  if idx < 0 || idx >= self.data.length() {
    if self.config.check_bounds {
      raise @kernel.Refused::OutOfBounds(
        "shared write at \{idx} outside [0, \{self.data.length()})",
      )
    }
    return
  }
  if self.config.check_races {
    if self.write_epoch[idx] == self.epoch && self.writer_tid[idx] != tid {
      raise @kernel.Refused::RaceDetected(
        "write-write race at shared[\{idx}] between tid \{self.writer_tid[idx]} and \{tid}",
      )
    }
    if self.read_epoch[idx] == self.epoch && self.reader_tid[idx] != tid {
      raise @kernel.Refused::RaceDetected(
        "write-after-read race at shared[\{idx}] between tid \{self.reader_tid[idx]} and \{tid}",
      )
    }
  }
  self.write_epoch[idx] = self.epoch
  self.writer_tid[idx] = tid
  self.writes = self.writes + 1
  self.data[idx] = val
}

///|
/// Advance the workgroup barrier epoch, enforcing uniform thread participation.
pub fn SharedMem::barrier(
  self : SharedMem,
  arrived_threads : Int32,
  expected_threads : Int32,
) -> Unit raise @kernel.Refused {
  if arrived_threads != expected_threads {
    raise @kernel.Refused::BarrierDeadlock(
      "barrier deadlock: \{arrived_threads}/\{expected_threads} threads arrived",
    )
  }
  self.epoch = self.epoch + 1
  self.flush_bank_wave()
}

///|
/// Advance a subgroup-level barrier, validating lane participation.
pub fn SharedMem::subgroup_barrier(
  self : SharedMem,
  arrived_lanes : Int32,
  subgroup_size : Int32,
) -> Unit raise @kernel.Refused {
  if arrived_lanes != subgroup_size {
    raise @kernel.Refused::BarrierDeadlock(
      "subgroup barrier deadlock: \{arrived_lanes}/\{subgroup_size} lanes arrived",
    )
  }
  self.subgroup_barriers = self.subgroup_barriers + 1
  self.flush_bank_wave()
}
