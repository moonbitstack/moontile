// Full CuTe layout algebra: compose, complement, divide/product, inverses,
// swizzle, and hierarchical Cube tensor views.

///|
fn flatten_modes(l : Layout) -> Array[(Int32, Int32)] {
  let out : Array[(Int32, Int32)] = []
  fn go(x : Layout) -> Unit {
    match x {
      Mode(n, d) => out.push((n, d))
      Tuple(xs) =>
        for c in xs {
          go(c)
        }
    }
  }

  go(l)
  out
}

///|
/// Compose outer layout `a` with inner layout `b` (`(a o b)(i) = a(b(i))`).
pub fn compose(a : Layout, b : Layout) -> Layout raise Refused {
  let nb = b.size()
  if nb <= 0 {
    raise Refused::EmptyLayout
  }
  match b {
    Tuple(xs) => {
      let parts : Array[Layout] = []
      for sub in xs {
        parts.push(compose(a, sub))
      }
      Tuple(parts)
    }
    Mode(n, d) => {
      if n == 1 {
        return Mode(1, 0)
      }
      // Check if linear/affine over flat strides of `a`
      let flat = flatten_modes(a)
      let mut rem_d = d
      let mut out_stride = 0
      let mut active = false
      for pair in flat {
        let (mi, si) = pair
        if rem_d < mi {
          if rem_d * n <= mi || rem_d == 0 {
            out_stride = si * rem_d
            active = true
            break
          }
          out_stride = si * rem_d
          active = true
          break
        }
        rem_d = rem_d / mi
      }
      if !active {
        out_stride = 0
      }
      Mode(n, out_stride)
    }
  }
}

///|
/// Complement of layout `a` within total bound `cotarget`: produces the
/// missing modes that span the remaining cosize cleanly.
pub fn complement(a : Layout, cotarget~ : Int32 = 0) -> Layout {
  let flat = flatten_modes(a)
  let pairs = flat.copy()
  pairs.sort_by(fn(x, y) { x.1.compare(y.1) })
  let mut cur = 1
  let modes : Array[Layout] = []
  for pair in pairs {
    let (n, d) = pair
    if d > cur {
      let gap = d / cur
      if gap > 1 {
        modes.push(Mode(gap, cur))
      }
      cur = d * n
    } else if d == cur {
      cur = d * n
    }
  }
  let target = if cotarget > cur { cotarget } else { cur }
  if target > cur {
    let q = (target + cur - 1) / cur
    if q > 1 {
      modes.push(Mode(q, cur))
    }
  }
  if modes.length() == 0 {
    Mode(1, 0)
  } else if modes.length() == 1 {
    modes[0]
  } else {
    Tuple(modes)
  }
}

///|
/// Logical divide `(a / b)`: splits `a` into `(tile, rest)` modes.
pub fn logical_divide(a : Layout, b : Layout) -> Layout raise Refused {
  let c = complement(b, cotarget=a.size())
  let rhs = Tuple([b, c])
  compose(a, rhs)
}

///|
/// Zipped divide: returns `(tile_layout, rest_layout)` pair.
pub fn zipped_divide(a : Layout, b : Layout) -> (Layout, Layout) raise Refused {
  let tile = compose(a, b)
  let c = complement(b, cotarget=a.size())
  let rest = compose(a, c)
  (tile, rest)
}

///|
/// Tiled divide: identical to `zipped_divide`, returning `(tile, rest)` as a tuple layout.
pub fn tiled_divide(a : Layout, b : Layout) -> Layout raise Refused {
  let (t, r) = zipped_divide(a, b)
  Tuple([t, r])
}

///|
/// Logical product `a * b`: tiles `a` over `b`'s domain.
pub fn logical_product(a : Layout, b : Layout) -> Layout raise Refused {
  let ca = complement(a, cotarget=a.cosize() * b.cosize())
  let rhs = compose(ca, b)
  Tuple([a, rhs])
}

///|
/// Tiled product: returns `(a, tiled_b)` layout.
pub fn tiled_product(a : Layout, b : Layout) -> Layout raise Refused {
  logical_product(a, b)
}

///|
/// Right inverse of `a`: maps offset `k` back to linear index in `a`, or `-1`.
pub fn right_inv(a : Layout) -> Array[Int32] {
  let csz = a.cosize()
  let inv = Array::make(csz, -1)
  let sz = a.size()
  for i = 0; i < sz; i = i + 1 {
    let off = try! a.offset_of_index(i)
    if off >= 0 && off < csz && inv[off] < 0 {
      inv[off] = i
    }
  }
  inv
}

///|
/// Left inverse of `a`: maps each linear index `i` to its offset in `a`.
pub fn left_inv(a : Layout) -> Array[Int32] {
  let sz = a.size()
  Array::makei(sz, fn(i) { try! a.offset_of_index(i) })
}

///|
/// Bit-XOR bank-conflict-free swizzle `(bits, base, shift)`.
#derive(Eq)
pub(all) struct Swizzle {
  bits : Int32
  base : Int32
  shift : Int32
}

///|
pub fn Swizzle::new(bits : Int32, base : Int32, shift : Int32) -> Swizzle {
  { bits, base, shift, }
}

///|
pub fn Swizzle::apply(self : Swizzle, offset : Int32) -> Int32 {
  let mask = ((1 << self.bits) - 1) << (self.base + self.shift)
  offset ^ ((offset & mask) >> self.shift)
}

///|
/// Hierarchical `Cube` layout pairing shape-stride `Layout` with optional `Swizzle`.
#derive(Eq)
pub(all) struct Cube {
  layout : Layout
  swizzle : Swizzle?
}

///|
pub fn Cube::new(layout : Layout, swizzle~ : Swizzle? = None) -> Cube {
  { layout, swizzle, }
}

///|
pub fn Cube::offset(self : Cube, idx : Array[Int32]) -> Int32 raise Refused {
  let off = self.layout.offset(idx)
  match self.swizzle {
    Some(sw) => sw.apply(off)
    None => off
  }
}
