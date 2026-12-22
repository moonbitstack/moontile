// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "emit_wgsl validates new ops, emit_wgsl_subgroups emits subgroup intrinsics, and TuneCache roundtrips" {
  let errs : Array[String] = []
  let check = fn(label : String, spec : @kernel.KernelSpec) -> String {
    @wgpu.emit_wgsl(spec) catch {
      @kernel.Refused::BackendFailure(msg) => {
        errs.push("\{label}: \{msg}")
        ""
      }
      _ => {
        errs.push("\{label}: failed")
        ""
      }
    }
  }
  let sm = @kernel.softmax_spec("sm", rows=2, cols=4)
  let sm_wgsl = check("softmax", sm)
  let sm_sg = @wgpu.emit_wgsl_subgroups(sm, subgroups=true)
  assert_true(
    sm_sg.contains("enable subgroups;") && sm_sg.contains("subgroupAdd"),
  )
  assert_true(sm_sg.contains("subgroupMax"))
  if !sm_wgsl.is_empty() {
    assert_true(sm_wgsl.contains("exp"))
    let sm_fallback = @wgpu.emit_wgsl_subgroups(sm, subgroups=false)
    assert_eq(sm_fallback, sm_wgsl)
  }

  let rms = @kernel.rmsnorm_spec("rms", rows=2, cols=4)
  let rms_sg = @wgpu.emit_wgsl_subgroups(rms, subgroups=true)
  assert_true(rms_sg.contains("subgroupAdd"))

  let rope = @kernel.rope_spec("rope", seq_len=2, head_dim=4)
  ignore(check("rope", rope))

  let qmm = @kernel.matmul_quant_spec("qmm", m=2, n=2, k=2, group_size=2)
  ignore(check("qmm", qmm))

  let attn = @kernel.flash_attn_spec("attn", seq_len=2, head_dim=2)
  ignore(check("attn", attn))

  let attn_ex = @kernel.flash_attn_spec(
    "attnx",
    seq_len=4,
    head_dim=2,
    causal=true,
    q_heads=2,
    kv_heads=1,
    window=2,
  )
  ignore(check("attnx", attn_ex))
  if !errs.is_empty() {
    fail(errs.join(" | "))
  }

  // TuneCache JSON roundtrip
  let cache = @wgpu.TuneCache::new()
  let key = @wgpu.TuneCache::key_for("lavapipe", qmm)
  cache.put(key, {
    name: "qmm",
    workgroup: (16, 16, 1),
    elapsed_ns: 42000L,
    used_timestamp_query: false,
  })
  assert_eq(cache.len(), 1)
  let json = cache.to_json()
  let restored = @wgpu.TuneCache::from_json(json)
  assert_eq(restored.len(), 1)
  let entry = restored.get(key).unwrap()
  assert_eq(entry.name, "qmm")
  assert_eq(entry.workgroup, (16, 16, 1))
  assert_eq(entry.elapsed_ns, 42000L)
}
