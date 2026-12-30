// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Boundary handling mode for padded spatial arrangements.
#derive(Eq, @debug.Debug)
pub(all) enum PadMode {
  Zero
  Clamp
  Reflect
  Mask
}

///|
priv enum Step {
  Tile(Array[Int32])
  Slide(
    window~ : Array[Int32],
    stride~ : Array[Int32],
    dilation~ : Array[Int32],
  )
  Pad(before~ : Array[Int32], after~ : Array[Int32], mode~ : PadMode)
  Expand(axis~ : Int32, factor~ : Int32)
  Permute(Array[Int32])
}

///|
/// Declarative spatial tile arrangement over a dense base shape.
pub struct Arrange {
  base_shape : Array[Int32]
  priv steps : Array[Step]
  priv current_shape : Array[Int32]
}

///|
fn copy_i32s(xs : Array[Int32]) -> Array[Int32] {
  let out : Array[Int32] = []
  for x in xs {
    out.push(x)
  }
  out
}

///|
/// Create an arrangement over a row-major base shape.
pub fn Arrange::from_shape(
  shape : Array[Int32],
) -> Arrange raise @layout.Refused {
  if shape.is_empty() {
    raise @layout.Refused::EmptyLayout
  }
  for dim in shape {
    if dim <= 0 {
      raise @layout.Refused::EmptyLayout
    }
  }
  { base_shape: copy_i32s(shape), steps: [], current_shape: copy_i32s(shape), }
}

///|
/// Current arranged logical shape.
pub fn Arrange::shape(self : Arrange) -> Array[Int32] {
  copy_i32s(self.current_shape)
}

///|
/// Current logical rank.
pub fn Arrange::rank(self : Arrange) -> Int32 {
  self.current_shape.length()
}

///|
/// Total number of logical elements addressed by this arrangement.
pub fn Arrange::size(self : Arrange) -> Int32 {
  let mut total = 1
  for d in self.current_shape {
    total = total * d
  }
  total
}

///|
/// Split each axis `i` into `(outer = dim_i / tile_i, inner = tile_i)` modes.
pub fn Arrange::tile(
  self : Arrange,
  tile_shape : Array[Int32],
) -> Arrange raise @layout.Refused {
  if tile_shape.length() != self.current_shape.length() {
    raise @layout.Refused::RankMismatch(
      want=self.current_shape.length(),
      got=tile_shape.length(),
    )
  }
  let next_shape : Array[Int32] = []
  for i in 0..<self.current_shape.length() {
    let dim = self.current_shape[i]
    let t = tile_shape[i]
    if t <= 0 || dim % t != 0 {
      raise @layout.Refused::NotDivisible(tile=t, size=dim)
    }
    next_shape.push(dim / t)
    next_shape.push(t)
  }
  let next_steps = self.steps.copy()
  next_steps.push(Tile(copy_i32s(tile_shape)))
  { base_shape: self.base_shape, steps: next_steps, current_shape: next_shape, }
}

///|
/// Zero-copy sliding window over all axes, expanding each axis `i` into
/// `(out_i, window_i)` modes.
pub fn Arrange::slide(
  self : Arrange,
  window~ : Array[Int32],
  stride~ : Array[Int32] = [],
  dilation~ : Array[Int32] = [],
) -> Arrange raise @layout.Refused {
  let r = self.current_shape.length()
  if window.length() != r {
    raise @layout.Refused::RankMismatch(want=r, got=window.length())
  }
  let eff_stride = if stride.is_empty() {
    Array::make(r, 1)
  } else {
    if stride.length() != r {
      raise @layout.Refused::RankMismatch(want=r, got=stride.length())
    }
    copy_i32s(stride)
  }
  let eff_dil = if dilation.is_empty() {
    Array::make(r, 1)
  } else {
    if dilation.length() != r {
      raise @layout.Refused::RankMismatch(want=r, got=dilation.length())
    }
    copy_i32s(dilation)
  }
  let next_shape : Array[Int32] = []
  for i in 0..<r {
    let dim = self.current_shape[i]
    let w = window[i]
    let s = eff_stride[i]
    let d = eff_dil[i]
    if w <= 0 || s <= 0 || d <= 0 {
      raise @layout.Refused::NotDivisible(tile=w, size=dim)
    }
    let span = (w - 1) * d + 1
    if span > dim {
      raise @layout.Refused::NotDivisible(tile=span, size=dim)
    }
    let out_dim = (dim - span) / s + 1
    next_shape.push(out_dim)
    next_shape.push(w)
  }
  let next_steps = self.steps.copy()
  next_steps.push(
    Slide(window=copy_i32s(window), stride=eff_stride, dilation=eff_dil),
  )
  { base_shape: self.base_shape, steps: next_steps, current_shape: next_shape, }
}

///|
/// Pad each axis with `before[i]` and `after[i]` virtual elements.
pub fn Arrange::pad(
  self : Arrange,
  before~ : Array[Int32],
  after~ : Array[Int32],
  mode~ : PadMode = Zero,
) -> Arrange raise @layout.Refused {
  let r = self.current_shape.length()
  if before.length() != r {
    raise @layout.Refused::RankMismatch(want=r, got=before.length())
  }
  if after.length() != r {
    raise @layout.Refused::RankMismatch(want=r, got=after.length())
  }
  let next_shape : Array[Int32] = []
  for i in 0..<r {
    if before[i] < 0 || after[i] < 0 {
      raise @layout.Refused::NotDivisible(tile=before[i], size=after[i])
    }
    next_shape.push(before[i] + self.current_shape[i] + after[i])
  }
  let next_steps = self.steps.copy()
  next_steps.push(Pad(before=copy_i32s(before), after=copy_i32s(after), mode~))
  { base_shape: self.base_shape, steps: next_steps, current_shape: next_shape, }
}

///|
/// Broadcast-expand a size-1 `axis` to `factor` repetitions.
pub fn Arrange::expand(
  self : Arrange,
  axis~ : Int32,
  factor~ : Int32,
) -> Arrange raise @layout.Refused {
  if axis < 0 || axis >= self.current_shape.length() {
    raise @layout.Refused::IndexOutOfRange(
      index=axis,
      size=self.current_shape.length(),
    )
  }
  if factor <= 0 || self.current_shape[axis] != 1 {
    raise @layout.Refused::NotDivisible(
      tile=factor,
      size=self.current_shape[axis],
    )
  }
  let next_shape = copy_i32s(self.current_shape)
  next_shape[axis] = factor
  let next_steps = self.steps.copy()
  next_steps.push(Expand(axis~, factor~))
  { base_shape: self.base_shape, steps: next_steps, current_shape: next_shape, }
}

///|
/// Reorder axes according to `order` (where new axis `i` reads old axis `order[i]`).
pub fn Arrange::permute(
  self : Arrange,
  order : Array[Int32],
) -> Arrange raise @layout.Refused {
  let r = self.current_shape.length()
  if order.length() != r {
    raise @layout.Refused::RankMismatch(want=r, got=order.length())
  }
  let seen = Array::make(r, false)
  let next_shape : Array[Int32] = []
  for ax in order {
    if ax < 0 || ax >= r || seen[ax] {
      raise @layout.Refused::IndexOutOfRange(index=ax, size=r)
    }
    seen[ax] = true
    next_shape.push(self.current_shape[ax])
  }
  let next_steps = self.steps.copy()
  next_steps.push(Permute(copy_i32s(order)))
  { base_shape: self.base_shape, steps: next_steps, current_shape: next_shape, }
}

///|
/// Product-zip two arrangements into a combined shape.
pub fn Arrange::zip(
  self : Arrange,
  other : Arrange,
) -> Arrange raise @layout.Refused {
  let combined = copy_i32s(self.current_shape)
  for d in other.current_shape {
    combined.push(d)
  }
  Arrange::from_shape(combined)
}
