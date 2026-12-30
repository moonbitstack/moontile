// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Execute `spec` with `Bf16` quantized rounding across inputs and outputs.
pub fn CpuBackend::execute_bf16(
  self : CpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[Array[Double]],
) -> Array[Array[Double]] raise {
  let q_in = inputs.map(arr => @kernel.quantize_tile(arr[:], @kernel.Bf16))
  let outs = self.execute(spec, q_in)
  outs.map(arr => @kernel.quantize_tile(arr[:], @kernel.Bf16))
}

///|
/// Parallel dequantization-fused `MatMulQuant` execution over `Int4`, `Int8`,
/// `Fp4`, `Fp8`, `F16`, `Bf16`, and OCP `MX` weight blocks.
pub fn cpu_matmul_quant(
  threads : Int32,
  m : Int32,
  n : Int32,
  k : Int32,
  weight_dtype : @kernel.TileDType,
  group_size : Int32,
  inputs : Array[Array[Double]],
) -> Array[Double] raise {
  if m <= 0 || n <= 0 {
    return []
  }
  let a = inputs[0]
  let b_q = inputs[1]
  let scales = inputs[2]
  let gs = if group_size < 1 { 1 } else { group_size }
  let tile_bytes = n * 8
  let out_buf = @slice.MutByteSlice::alloc(m * tile_bytes)
  let knobs = @omp.Knobs::new(threads~)
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(m),
      out_buf,
      tile_bytes~,
      (ctx, tile) => {
        let r = ctx.block_x
        let acc = Array::make(n, 0.0)
        for kk in 0..<k {
          let av = a[r * k + kk]
          for c in 0..<n {
            let b_idx = kk * n + c
            let g = b_idx / gs
            let sc = if g < scales.length() { scales[g] } else { 1.0 }
            let w = @kernel.quantize_scalar(b_q[b_idx], weight_dtype) * sc
            acc[c] = acc[c] + av * w
          }
        }
        for c in 0..<n {
          tile.put_f64(c * 8, acc[c])
        }
      },
      knobs~,
    ),
  )
  read_f64_array(out_buf, m * n)
}

///|
/// Execute an OCP Microscaling (`MX` v1.0) dot product of two `Float` slices
/// chunked into 32-element shared `Ue8m0` blocks via `@moonnum/fp`.
pub fn cpu_mx_dot_f32(
  a : ArrayView[Float],
  b : ArrayView[Float],
  format~ : @kernel.TileDType = @kernel.MxFp8E4M3,
) -> Float raise @kernel.Refused {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let fmt = match format.mx_format() {
    Some(f) => f
    None =>
      raise @kernel.Refused::InvalidSpec(
        "cpu_mx_dot_f32 requires an MX TileDType",
      )
  }
  let mut total = 0.0F
  let mut i = 0
  while i < n {
    let end = if i + 32 <= n { i + 32 } else { n }
    let chunk_a = Array::make(32, 0.0F)
    let chunk_b = Array::make(32, 0.0F)
    for j in i..<end {
      chunk_a[j - i] = a[j]
      chunk_b[j - i] = b[j]
    }
    let ma = @kernel.quantize_mx_block(chunk_a[:], format=fmt)
    let mb = @kernel.quantize_mx_block(chunk_b[:], format=fmt)
    total = total + @kernel.mx_dot_block(ma, mb)
    i = end
  }
  total
}
