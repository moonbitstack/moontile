// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn encode_f32_le(values : Array[Double]) -> Bytes {
  let out : Array[Byte] = Array(capacity=values.length() * 4)
  for v in values {
    let bits = Float::from_double(v).reinterpret_as_uint()
    for i in 0..<4 {
      out.push(((bits >> (i * 8)) & 0xFFU).to_byte())
    }
  }
  Bytes::from_array(out)
}

///|
fn decode_f32_le(bytes : Bytes, count : Int32) -> Array[Double] {
  let out = Array::make(count, 0.0)
  for i in 0..<count {
    let base = i * 4
    let bits = bytes[base].to_uint() |
      (bytes[base + 1].to_uint() << 8) |
      (bytes[base + 2].to_uint() << 16) |
      (bytes[base + 3].to_uint() << 24)
    out[i] = Float::reinterpret_from_uint(bits).to_double()
  }
  out
}

///|
fn ceil_div(a : Int32, b : Int32) -> Int32 {
  if b <= 0 || a <= 0 {
    1
  } else {
    (a + b - 1) / b
  }
}

///|
fn entry_name(spec : @kernel.KernelSpec) -> String {
  match spec.tier {
    Raw(wgsl=_, entry~, workgroup=_) => entry
    _ => "main"
  }
}

///|
#cfg(target="native")
fn make_shader_module(
  device : @moonwgpu.Device,
  spec : @kernel.KernelSpec,
) -> @moonwgpu.ShaderModule raise {
  let words = emit_spirv(spec)
  device.create_shader_module(
    descriptor=@types.ShaderModuleDescriptor::spirv(label=spec.name, words~),
  )
}

///|
#cfg(not(target="native"))
fn make_shader_module(
  device : @moonwgpu.Device,
  spec : @kernel.KernelSpec,
) -> @moonwgpu.ShaderModule raise {
  let source = emit_wgsl(spec)
  device.create_shader_module(
    descriptor=@types.ShaderModuleDescriptor::wgsl(label=spec.name, source~),
  )
}

///|
fn dispatch_grid(spec : @kernel.KernelSpec) -> (Int32, Int32, Int32) {
  let wg_x = if spec.workgroup.0 <= 0 { 1 } else { spec.workgroup.0 }
  let wg_y = if spec.workgroup.1 <= 0 { 1 } else { spec.workgroup.1 }
  match spec.op {
    Gemm(m~, n~, k=_) | MatMulQuant(m~, n~, k=_, ..) =>
      (ceil_div(n, wg_x), ceil_div(m, wg_y), 1)
    RmsNorm(rows~, cols=_, eps=_)
    | Softmax(rows~, ..)
    | ReindexReduce(rows~, ..)
    | AssocScan(rows~, ..) => (ceil_div(rows, wg_x), 1, 1)
    ChunkSsm(state_dim~, ..) => (ceil_div(state_dim, wg_x), 1, 1)
    FlashAttn(seq_len~, ..) | Rope(seq_len~, ..) =>
      (ceil_div(seq_len, 16), 1, 1)
    FlashAttnEx(seq_len~, q_heads~, ..) | FlashAttn3(seq_len~, q_heads~, ..) =>
      (ceil_div(q_heads * seq_len, 16), 1, 1)
    _ => (ceil_div(spec.outputs[0].len, wg_x), 1, 1)
  }
}

///|
fn wgpu_nd_output_shape(
  spec : @kernel.KernelSpec,
  flat_len : Int32,
) -> Array[Int32] {
  match spec.op {
    Gemm(m~, n~, ..) | MatMulQuant(m~, n~, ..) => [m, n]
    RmsNorm(rows~, cols~, ..)
    | Softmax(rows~, cols~)
    | AssocScan(rows~, cols~, ..) => [rows, cols]
    FlashAttn(seq_len~, head_dim~) | Rope(seq_len~, head_dim~, ..) =>
      [seq_len, head_dim]
    FlashAttnEx(seq_len~, head_dim~, q_heads~, ..)
    | FlashAttn3(seq_len~, head_dim~, q_heads~, ..) =>
      [q_heads, seq_len, head_dim]
    ChunkSsm(seq_len~, state_dim~, ..) => [seq_len, state_dim]
    Conv2d(h~, w~, kh~, kw~, stride~, pad~) =>
      [(h + 2 * pad - kh) / stride + 1, (w + 2 * pad - kw) / stride + 1]
    Reindex(out_len~, ..) => [out_len]
    ReindexReduce(rows~, ..) => [rows]
    Elementwise(_) | Program(_) => [flat_len]
  }
}
