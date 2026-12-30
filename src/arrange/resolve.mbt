// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
