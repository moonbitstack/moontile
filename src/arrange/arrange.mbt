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
fn reflect_coord(coord : Int32, limit : Int32) -> Int32 {
  if limit <= 1 {
    return 0
  }
  let mut c = coord
  while c < 0 || c >= limit {
    if c < 0 {
      c = -c - 1
    } else {
      c = 2 * limit - 1 - c
    }
  }
  c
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

///|
/// Resolve a logical coordinate into `(linear_base_offset, in_bounds_mask)`.
pub fn Arrange::resolve(
  self : Arrange,
  coords : Array[Int32],
) -> (Int32, Bool) raise @layout.Refused {
  if coords.length() != self.current_shape.length() {
    raise @layout.Refused::RankMismatch(
      want=self.current_shape.length(),
      got=coords.length(),
    )
  }
  for i in 0..<coords.length() {
    if coords[i] < 0 || coords[i] >= self.current_shape[i] {
      raise @layout.Refused::IndexOutOfRange(
        index=coords[i],
        size=self.current_shape[i],
      )
    }
  }
  let shapes : Array[Array[Int32]] = [self.base_shape]
  let mut cur = self.base_shape
  for step in self.steps {
    let next : Array[Int32] = []
    match step {
      Tile(tile_shape) =>
        for i in 0..<cur.length() {
          next.push(cur[i] / tile_shape[i])
          next.push(tile_shape[i])
        }
      Slide(window~, stride~, dilation~) =>
        for i in 0..<cur.length() {
          let span = (window[i] - 1) * dilation[i] + 1
          next.push((cur[i] - span) / stride[i] + 1)
          next.push(window[i])
        }
      Pad(before~, after~, mode=_) =>
        for i in 0..<cur.length() {
          next.push(before[i] + cur[i] + after[i])
        }
      Expand(axis~, factor~) =>
        for i in 0..<cur.length() {
          next.push(if i == axis { factor } else { cur[i] })
        }
      Permute(order) =>
        for ax in order {
          next.push(cur[ax])
        }
    }
    shapes.push(next)
    cur = next
  }

  let mut c = copy_i32s(coords)
  let mut valid = true
  let mut s_idx = self.steps.length() - 1
  while s_idx >= 0 {
    let step = self.steps[s_idx]
    let prev_shape = shapes[s_idx]
    match step {
      Tile(tile_shape) => {
        let prev : Array[Int32] = []
        for i in 0..<prev_shape.length() {
          prev.push(c[2 * i] * tile_shape[i] + c[2 * i + 1])
        }
        c = prev
      }
      Slide(window=_, stride~, dilation~) => {
        let prev : Array[Int32] = []
        for i in 0..<prev_shape.length() {
          prev.push(c[2 * i] * stride[i] + c[2 * i + 1] * dilation[i])
        }
        c = prev
      }
      Pad(before~, after=_, mode~) => {
        let prev : Array[Int32] = []
        for i in 0..<prev_shape.length() {
          let raw = c[i] - before[i]
          let limit = prev_shape[i]
          if raw < 0 || raw >= limit {
            match mode {
              Zero | Mask => {
                valid = false
                prev.push(0)
              }
              Clamp => prev.push(if raw < 0 { 0 } else { limit - 1 })
              Reflect => prev.push(reflect_coord(raw, limit))
            }
          } else {
            prev.push(raw)
          }
        }
        c = prev
      }
      Expand(axis~, factor=_) => c[axis] = 0
      Permute(order) => {
        let prev = Array::make(prev_shape.length(), 0)
        for i in 0..<order.length() {
          prev[order[i]] = c[i]
        }
        c = prev
      }
    }
    s_idx = s_idx - 1
  }
  let base_layout = @layout.compact(self.base_shape)
  let offset = if valid { base_layout.offset(c) } else { 0 }
  (offset, valid)
}

///|
/// Materialise a pure affine arrangement (without `Pad`) into `@layout.Layout`.
pub fn Arrange::to_layout(self : Arrange) -> @layout.Layout? {
  for step in self.steps {
    if step is Pad(_) {
      return None
    }
  }
  let base = @layout.compact(self.base_shape)
  if self.steps.is_empty() {
    return Some(base)
  }
  let mut cur = base
  for step in self.steps {
    match step {
      Tile(tile_shape) => {
        let sh = cur.shape()
        let st = cur.strides()
        let modes : Array[@layout.Layout] = []
        for i in 0..<sh.length() {
          modes.push(@layout.Mode(sh[i] / tile_shape[i], st[i] * tile_shape[i]))
          modes.push(@layout.Mode(tile_shape[i], st[i]))
        }
        cur = @layout.Tuple(modes)
      }
      Slide(window~, stride~, dilation~) => {
        let sh = cur.shape()
        let st = cur.strides()
        let modes : Array[@layout.Layout] = []
        for i in 0..<sh.length() {
          let span = (window[i] - 1) * dilation[i] + 1
          modes.push(
            @layout.Mode((sh[i] - span) / stride[i] + 1, st[i] * stride[i]),
          )
          modes.push(@layout.Mode(window[i], st[i] * dilation[i]))
        }
        cur = @layout.Tuple(modes)
      }
      Expand(axis~, factor~) => {
        let sh = cur.shape()
        let st = cur.strides()
        let modes : Array[@layout.Layout] = []
        for i in 0..<sh.length() {
          if i == axis {
            modes.push(@layout.Mode(factor, 0))
          } else {
            modes.push(@layout.Mode(sh[i], st[i]))
          }
        }
        cur = @layout.Tuple(modes)
      }
      Permute(order) => {
        let sh = cur.shape()
        let st = cur.strides()
        let modes : Array[@layout.Layout] = []
        for ax in order {
          modes.push(@layout.Mode(sh[ax], st[ax]))
        }
        cur = @layout.Tuple(modes)
      }
      Pad(_) => return None
    }
  }
  Some(cur)
}
