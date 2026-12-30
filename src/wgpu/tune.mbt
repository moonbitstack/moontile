// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Open runner contract allowing custom timing harnesses to plug into autotune.
pub(open) trait TuneRunner {
  /// Time one candidate kernel and return elapsed nanoseconds.
  fn time_candidate(Self, @kernel.KernelSpec, Array[Array[Double]]) -> Int64 raise
}

///|
/// Prune autotune candidates whose workgroup size or shared memory exceeds
/// the limits declared in `config`.
pub fn prune_candidates(
  candidates : Array[@kernel.KernelSpec],
  config : @kernel.TileConfig,
) -> Array[@kernel.KernelSpec] {
  let kept : Array[@kernel.KernelSpec] = []
  for spec in candidates {
    let invocations = spec.workgroup.0 * spec.workgroup.1 * spec.workgroup.2
    if invocations <= 0 || invocations > config.max_workgroup_size {
      continue
    }
    let shared_ok = match spec.tier {
      Staged(shared_bytes~, ..) => shared_bytes <= config.max_shared_bytes
      _ => true
    }
    if shared_ok {
      kept.push(spec)
    }
  }
  kept
}

///|
/// Timing summary for one autotuned kernel candidate.
pub(all) struct CandidateTiming {
  name : String
  workgroup : (Int32, Int32, Int32)
  elapsed_ns : Int64
  used_timestamp_query : Bool
}

///|
/// Autotuning result across a candidate pool.
pub(all) struct TuneResult {
  best_index : Int32
  best_spec : @kernel.KernelSpec
  adapter_name : String
  timings : Array[CandidateTiming]
}

///|
/// Persistent JSON-serializable cache mapping `(adapter_name, op_signature)` to
/// the winning `CandidateTiming` discovered by `autotune`.
struct TuneCache {
  entries : Map[String, CandidateTiming]
  mut hits : Int32
  mut misses : Int32
}

///|
/// Create an empty `TuneCache`.
pub fn TuneCache::new() -> TuneCache {
  { entries: Map([]), hits: 0, misses: 0, }
}

///|
fn elem_tag(op : @kernel.ElemOp) -> String {
  match op {
    Add => "add"
    Sub => "sub"
    Mul => "mul"
    Div => "div"
    Relu => "relu"
    Scale(s) => "scale:\{s}"
    Fma(s, b) => "fma:\{s}:\{b}"
  }
}

///|
fn dtype_tag(dt : @kernel.TileDType) -> String {
  match dt {
    F64 => "f64"
    F32 => "f32"
    F16 => "f16"
    Bf16 => "bf16"
    F8E4M3 | MxFp8E4M3 => "f8e4m3"
    F8E5M2 | MxFp8E5M2 => "f8e5m2"
    MxFp6E3M2 => "mxfp6e3m2"
    Fp4E2M1 | MxFp4E2M1 => "fp4e2m1"
    Int8 | MxInt8 => "i8"
    Int4 => "i4"
  }
}

///|
fn reduce_tag(r : @kernel.ReduceKind) -> String {
  match r {
    Sum => "sum"
    Max => "max"
    Min => "min"
  }
}

///|
/// Build a deterministic cache key from `(adapter_name, spec)`.
pub fn TuneCache::key_for(
  adapter_name : String,
  spec : @kernel.KernelSpec,
) -> String {
  let op_sig = match spec.op {
    Elementwise(op) => "elem:\{elem_tag(op)}:\{spec.outputs[0].len}"
    Gemm(m~, n~, k~) => "gemm:\{m}x\{n}x\{k}"
    RmsNorm(rows~, cols~, ..) => "rmsnorm:\{rows}x\{cols}"
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) =>
      "conv2d:\{h}x\{w}:\{kh}x\{kw}:\{stride}:\{pad}"
    FlashAttn(seq_len~, head_dim~) => "attn:\{seq_len}x\{head_dim}"
    FlashAttnEx(seq_len~, head_dim~, causal~, q_heads~, kv_heads~, window~) =>
      "attnx:\{q_heads}/\{kv_heads}:\{seq_len}x\{head_dim}:\{causal}:\{window}"
    FlashAttn3(
      seq_len~,
      head_dim~,
      causal~,
      q_heads~,
      kv_heads~,
      window~,
      paged_kv~,
      ..
    ) =>
      "attn3:\{q_heads}/\{kv_heads}:\{seq_len}x\{head_dim}:\{causal}:\{window}:\{paged_kv}"
    Rope(seq_len~, head_dim~, ..) => "rope:\{seq_len}x\{head_dim}"
    Softmax(rows~, cols~) => "softmax:\{rows}x\{cols}"
    MatMulQuant(m~, n~, k~, weight_dtype~, group_size~) =>
      "qmm:\{m}x\{n}x\{k}:\{dtype_tag(weight_dtype)}:\{group_size}"
    Reindex(out_len~, ..) => "reindex:\{out_len}"
    ReindexReduce(rows~, cols~, reduce~, ..) =>
      "reindex_red:\{rows}x\{cols}:\{reduce_tag(reduce)}"
    AssocScan(rows~, cols~, ..) => "scan:\{rows}x\{cols}"
    ChunkSsm(seq_len~, state_dim~, chunk_size~) =>
      "ssm:\{seq_len}x\{state_dim}:\{chunk_size}"
    Program(prog) => "prog:\{prog.name}:\{prog.out_len}"
  }
  "\{adapter_name}|" + op_sig
}

///|
/// Look up a cached winning timing by key.
pub fn TuneCache::get(self : TuneCache, key : String) -> CandidateTiming? {
  self.entries.get(key)
}

///|
/// Insert or overwrite a cached winning timing for `key`.
pub fn TuneCache::put(
  self : TuneCache,
  key : String,
  timing : CandidateTiming,
) -> Unit {
  self.entries[key] = timing
}

///|
/// Number of entries currently stored in the cache.
pub fn TuneCache::len(self : TuneCache) -> Int32 {
  self.entries.length()
}

///|
/// Number of `autotune_cached` lookups satisfied without re-timing.
pub fn TuneCache::hits(self : TuneCache) -> Int32 {
  self.hits
}

///|
/// Number of `autotune_cached` lookups that required live benchmarking.
pub fn TuneCache::misses(self : TuneCache) -> Int32 {
  self.misses
}

///|
/// Serialize the cache entries to a JSON string for disk persistence.
pub fn TuneCache::to_json(self : TuneCache) -> String {
  let obj : Map[String, Json] = Map([])
  for key, t in self.entries {
    obj[key] = Json::object({
      "name": Json::string(t.name),
      "wx": Json::number(t.workgroup.0.to_double()),
      "wy": Json::number(t.workgroup.1.to_double()),
      "wz": Json::number(t.workgroup.2.to_double()),
      "elapsed_ns": Json::number(t.elapsed_ns.to_double()),
      "ts": Json::boolean(t.used_timestamp_query),
    })
  }
  @moonjson.dumps(Json::object(obj))
}

///|
/// Restore a `TuneCache` from a JSON string produced by `TuneCache::to_json`.
pub fn TuneCache::from_json(raw : String) -> TuneCache raise @kernel.Refused {
  let parsed = @moonjson.loads(raw, flavor=@moonjson.strict) catch {
    err =>
      raise @kernel.Refused::InvalidSpec(
        "invalid TuneCache JSON: " + err.message(),
      )
  }
  let cache = TuneCache::new()
  match parsed {
    Object(map) =>
      for key, val in map {
        match val {
          Object(entry) => {
            let name = match entry.get("name") {
              Some(String(s)) => s
              _ => ""
            }
            let wx = match entry.get("wx") {
              Some(Number(n, ..)) => n.to_int()
              _ => 1
            }
            let wy = match entry.get("wy") {
              Some(Number(n, ..)) => n.to_int()
              _ => 1
            }
            let wz = match entry.get("wz") {
              Some(Number(n, ..)) => n.to_int()
              _ => 1
            }
            let elapsed_ns = match entry.get("elapsed_ns") {
              Some(Number(n, ..)) => n.to_int64()
              _ => 0L
            }
            let used_timestamp_query = match entry.get("ts") {
              Some(True) => true
              _ => false
            }
            cache.entries[key] = {
              name,
              workgroup: (wx, wy, wz),
              elapsed_ns,
              used_timestamp_query,
            }
          }
          _ => ()
        }
      }
    _ =>
      raise @kernel.Refused::InvalidSpec("TuneCache root must be JSON object")
  }
  cache
}

///|
/// Benchmark and select the fastest kernel configuration in `candidates`.
pub fn autotune(
  device : @moonwgpu.Device,
  candidates : Array[@kernel.KernelSpec],
  inputs : Array[Array[Double]],
  adapter_name~ : String = "moonwgpu",
  trials~ : Int32 = 2,
  seed~ : UInt64 = 1UL,
) -> TuneResult raise {
  if candidates.is_empty() {
    raise @kernel.Refused::InvalidSpec("autotune requires at least 1 candidate")
  }
  let backend = WgpuBackend::new(device, adapter_name~)
  let has_ts = device.features().contains(@types.FeatureName::TimestampQuery)
  let seed_bytes = FixedArray::make(32, b'\x00')
  for i in 0..<8 {
    seed_bytes[i] = ((seed >> (i * 8)) & 0xFFUL).to_byte()
  }
  let rng = @moonrand.seeded(Bytes::from_array(seed_bytes)[:])
  let n_trials = if trials <= 0 { 1 } else { trials }

  let totals : Array[Int64] = Array::make(candidates.length(), 0L)
  let order : Array[Int32] = Array::makei(candidates.length(), fn(i) { i })
  for _ in 0..<n_trials {
    @moonrand.shuffle(rng, order)
    for idx in order {
      let t0 = @bench.monotonic_clock_start()
      ignore(backend.execute(candidates[idx], inputs))
      let dt = @bench.monotonic_clock_end(t0).to_int64()
      totals[idx] = totals[idx] + dt
    }
  }

  let timings : Array[CandidateTiming] = []
  let mut best_index : Int32 = 0
  let mut best_ns : Int64 = totals[0]
  for i, spec in candidates {
    let avg = totals[i] / n_trials.to_int64()
    if totals[i] < best_ns {
      best_ns = totals[i]
      best_index = i
    }
    timings.push({
      name: spec.name,
      workgroup: spec.workgroup,
      elapsed_ns: avg,
      used_timestamp_query: has_ts,
    })
  }
  { best_index, best_spec: candidates[best_index], adapter_name, timings, }
}

///|
/// Cached autotuning: returns the stored winner immediately when
/// `(adapter_name, candidates[0].op)` hits `cache`, otherwise benchmarks via
/// `autotune` and records the winning entry in `cache`.
pub fn autotune_cached(
  device : @moonwgpu.Device,
  candidates : Array[@kernel.KernelSpec],
  inputs : Array[Array[Double]],
  cache : TuneCache,
  adapter_name~ : String = "moonwgpu",
  trials~ : Int32 = 2,
  seed~ : UInt64 = 1UL,
) -> TuneResult raise {
  if candidates.is_empty() {
    raise @kernel.Refused::InvalidSpec(
      "autotune_cached requires at least 1 candidate",
    )
  }
  let key = TuneCache::key_for(adapter_name, candidates[0])
  match cache.get(key) {
    Some(hit) => {
      cache.hits = cache.hits + 1
      let mut idx : Int32 = 0
      for i, spec in candidates {
        if spec.name == hit.name && spec.workgroup == hit.workgroup {
          idx = i
          break
        }
      }
      {
        best_index: idx,
        best_spec: candidates[idx],
        adapter_name,
        timings: [hit],
      }
    }
    None => {
      cache.misses = cache.misses + 1
      let res = autotune(
        device,
        candidates,
        inputs,
        adapter_name~,
        trials~,
        seed~,
      )
      cache.put(key, res.timings[res.best_index])
      res
    }
  }
}
