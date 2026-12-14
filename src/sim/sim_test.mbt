// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "SimBackend Auto and Staged tiers agree bit-for-bit on GEMM and RmsNorm" {
  let sim = @sim.SimBackend::new()
  let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
  let auto_g = @kernel.gemm_spec("gemm_auto", m=2, n=2, k=3, staged=false)
  let staged_g = @kernel.gemm_spec("gemm_staged", m=2, n=2, k=3, staged=true)
  let (out_auto, _) = sim.run_traced(auto_g, [a, b])
  let (out_staged, trace) = sim.run_traced(staged_g, [a, b])
  assert_eq(out_auto[0], [58.0, 64.0, 139.0, 154.0])
  assert_eq(out_staged[0], out_auto[0])
  assert_true(trace.barriers_hit > 0)
  assert_true(trace.shared_reads > 0)

  let x = [3.0, 4.0]
  let w = [1.0, 2.0]
  let rms_a = @kernel.rmsnorm_spec(
    "rms_a",
    rows=1,
    cols=2,
    eps=0.0,
    staged=false,
  )
  let rms_s = @kernel.rmsnorm_spec(
    "rms_s",
    rows=1,
    cols=2,
    eps=0.0,
    staged=true,
  )
  assert_eq(sim.execute(rms_a, [x, w]), sim.execute(rms_s, [x, w]))
}

///|
test "SharedMem detects out-of-bounds, write-write races, and barrier deadlocks" {
  let sm = @sim.SharedMem::new(4)
  let oob : Result[Unit, Error] = Ok(sm.write(0, 4, 1.0)) catch { e => Err(e) }
  assert_true(oob is Err(@kernel.Refused::OutOfBounds(_)))

  sm.write(0, 1, 2.0)
  let race : Result[Unit, Error] = Ok(sm.write(1, 1, 3.0)) catch { e => Err(e) }
  assert_true(race is Err(@kernel.Refused::RaceDetected(_)))

  let deadlock : Result[Unit, Error] = Ok(sm.barrier(3, 4)) catch {
    e => Err(e)
  }
  assert_true(deadlock is Err(@kernel.Refused::BarrierDeadlock(_)))
}
