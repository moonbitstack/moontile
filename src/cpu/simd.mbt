// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Register-blocked 4-wide unrolled `f32` dot product directly over mutable byte
/// slices (zero `Array[Double]` widening allocation).
pub fn dot_f32_slice(
  a : @slice.MutByteSlice,
  a_off : Int32,
  b : @slice.MutByteSlice,
  b_off : Int32,
  len : Int32,
) -> Float raise {
  let mut acc0 = 0.0F
  let mut acc1 = 0.0F
  let mut acc2 = 0.0F
  let mut acc3 = 0.0F
  let mut i = 0
  while i + 4 <= len {
    let off_a = a_off + i * 4
    let off_b = b_off + i * 4
    acc0 = acc0 +
      a.get_f32(off_a, order=Little) * b.get_f32(off_b, order=Little)
    acc1 = acc1 +
      a.get_f32(off_a + 4, order=Little) * b.get_f32(off_b + 4, order=Little)
    acc2 = acc2 +
      a.get_f32(off_a + 8, order=Little) * b.get_f32(off_b + 8, order=Little)
    acc3 = acc3 +
      a.get_f32(off_a + 12, order=Little) * b.get_f32(off_b + 12, order=Little)
    i = i + 4
  }
  let mut acc = acc0 + acc1 + (acc2 + acc3)
  while i < len {
    acc = acc +
      a.get_f32(a_off + i * 4, order=Little) *
      b.get_f32(b_off + i * 4, order=Little)
    i = i + 1
  }
  acc
}

///|
/// Register-blocked `f32` AXPY row update directly on `@slice.MutByteSlice`.
pub fn axpy_f32_slice(
  acc : Array[Float],
  alpha : Float,
  b : Array[Float],
  b_row : Int32,
  n : Int32,
) -> Unit {
  let mut c = 0
  while c + 4 <= n {
    acc[c] = acc[c] + alpha * b[b_row + c]
    acc[c + 1] = acc[c + 1] + alpha * b[b_row + c + 1]
    acc[c + 2] = acc[c + 2] + alpha * b[b_row + c + 2]
    acc[c + 3] = acc[c + 3] + alpha * b[b_row + c + 3]
    c = c + 4
  }
  while c < n {
    acc[c] = acc[c] + alpha * b[b_row + c]
    c = c + 1
  }
}

///|
/// Cache-tiled 4-wide `f32` GEMM row micro-kernel writing directly into `tile`.
pub fn gemm_row_f32_tile(
  a : Array[Float],
  b : Array[Float],
  r : Int32,
  n : Int32,
  k : Int32,
  tile : @slice.MutByteSlice,
) -> Unit raise {
  let acc = Array::make(n, 0.0F)
  let bk = 16
  let mut k0 = 0
  while k0 < k {
    let k1 = if k0 + bk <= k { k0 + bk } else { k }
    for kk in k0..<k1 {
      let av = a[r * k + kk]
      axpy_f32_slice(acc, av, b, kk * n, n)
    }
    k0 = k0 + bk
  }
  for c in 0..<n {
    tile.put_f32(c * 4, acc[c])
  }
}

///|
/// Tight 4-wide unrolled `Float` execution path avoiding `Double` widening
/// inside inner GEMM/Elementwise loops.
pub fn CpuBackend::execute_f32(
  self : CpuBackend,
  spec : @kernel.KernelSpec,
  inputs : Array[Array[Float]],
) -> Array[Array[Float]] raise {
  match spec.op {
    Gemm(m~, n~, k~) => {
      if m <= 0 || n <= 0 {
        return [[]]
      }
      let a = inputs[0]
      let b = inputs[1]
      let out = Array::make(m * n, 0.0F)
      let knobs = @omp.Knobs::new(threads=self.threads)
      let tile_bytes = n * 4
      let out_buf = @slice.MutByteSlice::alloc(m * tile_bytes)
      ignore(
        @omp.dispatch_grid_par(
          @omp.Grid3::new(m),
          out_buf,
          tile_bytes~,
          (ctx, tile) => gemm_row_f32_tile(a, b, ctx.block_x, n, k, tile),
          knobs~,
        ),
      )
      for i in 0..<(m * n) {
        out[i] = out_buf.get_f32(i * 4)
      }
      [out]
    }
    Elementwise(op) => {
      let len = spec.outputs[0].len
      let a = inputs[0]
      let b = if inputs.length() > 1 { inputs[1] } else { a }
      let out = Array::make(len, 0.0F)
      let mut i = 0
      while i < len {
        let av = a[i].to_double()
        let bv = b[i].to_double()
        out[i] = Float::from_double(eval_elem(op, av, bv))
        i = i + 1
      }
      [out]
    }
    _ => {
      let d_in = inputs.map(arr => arr.map(fn(v) { v.to_double() }))
      let d_out = self.execute(spec, d_in)
      d_out.map(arr => arr.map(fn(v) { Float::from_double(v) }))
    }
  }
}

///|
/// Execute an `f32` GEMM directly on mutable byte slices without `Array[Double]`
/// or `Array[Float]` staging allocations.
pub fn gemm_f32_slices(
  self : CpuBackend,
  a : @slice.MutByteSlice,
  b : @slice.MutByteSlice,
  c : @slice.MutByteSlice,
  m : Int32,
  n : Int32,
  k : Int32,
) -> Unit raise {
  let knobs = @omp.Knobs::new(threads=self.threads)
  let tile_bytes = n * 4
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(m),
      c,
      tile_bytes~,
      (ctx, tile) => {
        let r = ctx.block_x
        let acc = Array::make(n, 0.0F)
        for kk in 0..<k {
          let av = a.get_f32((r * k + kk) * 4, order=Little)
          let mut col = 0
          while col + 4 <= n {
            let b_off = (kk * n + col) * 4
            acc[col] = acc[col] + av * b.get_f32(b_off, order=Little)
            acc[col + 1] = acc[col + 1] +
              av * b.get_f32(b_off + 4, order=Little)
            acc[col + 2] = acc[col + 2] +
              av * b.get_f32(b_off + 8, order=Little)
            acc[col + 3] = acc[col + 3] +
              av * b.get_f32(b_off + 12, order=Little)
            col = col + 4
          }
          while col < n {
            acc[col] = acc[col] +
              av * b.get_f32((kk * n + col) * 4, order=Little)
            col = col + 1
          }
        }
        for col in 0..<n {
          tile.put_f32(col * 4, acc[col], order=Little)
        }
      },
      knobs~,
    ),
  )
}

///|
/// Execute an `f32` elementwise op directly on mutable byte slices without
/// `Array[Double]` or `Array[Float]` staging allocations.
pub fn elem_f32_slices(
  self : CpuBackend,
  op : @kernel.ElemOp,
  a : @slice.MutByteSlice,
  b : @slice.MutByteSlice,
  out : @slice.MutByteSlice,
  len : Int32,
) -> Unit raise {
  if len <= 0 {
    return
  }
  if len <= 64 {
    for i in 0..<len {
      let off = i * 4
      let av = a.get_f32(off, order=Little)
      let bv = b.get_f32(off, order=Little)
      let rv = match op {
        Add => av + bv
        Sub => av - bv
        Mul => av * bv
        Div => if bv == 0.0F { 0.0F } else { av / bv }
        Relu => if av > 0.0F { av } else { 0.0F }
        Scale(s) => av * Float::from_double(s)
        Fma(s, bias) => av * Float::from_double(s) + Float::from_double(bias)
      }
      out.put_f32(off, rv, order=Little)
    }
    return
  }
  let knobs = @omp.Knobs::new(threads=self.threads)
  let tile_elems = if len % 64 == 0 {
    64
  } else if len % 16 == 0 {
    16
  } else if len % 4 == 0 {
    4
  } else {
    1
  }
  let tiles = len / tile_elems
  ignore(
    @omp.dispatch_grid_par(
      @omp.Grid3::new(tiles),
      out,
      tile_bytes=tile_elems * 4,
      (ctx, tile) => {
        let base = ctx.block_x * tile_elems
        let end = if base + tile_elems <= len { base + tile_elems } else { len }
        for i in base..<end {
          let off = i * 4
          let av = a.get_f32(off, order=Little)
          let bv = b.get_f32(off, order=Little)
          let rv = match op {
            Add => av + bv
            Sub => av - bv
            Mul => av * bv
            Div => if bv == 0.0F { 0.0F } else { av / bv }
            Relu => if av > 0.0F { av } else { 0.0F }
            Scale(s) => av * Float::from_double(s)
            Fma(s, bias) =>
              av * Float::from_double(s) + Float::from_double(bias)
          }
          tile.put_f32((i - base) * 4, rv, order=Little)
        }
      },
      knobs~,
    ),
  )
}
