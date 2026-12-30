// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn obj(pairs : Array[(String, Json)]) -> Json {
  Json::object(Map(pairs))
}

///|
fn jint(x : Int32) -> Json {
  Json::number(x.to_double())
}

///|
fn jints(xs : Array[Int32]) -> Json {
  let out : Array[Json] = []
  for x in xs {
    out.push(jint(x))
  }
  Json::array(out)
}

///|
fn csv(xs : Array[Int32]) -> String {
  let parts : Array[String] = []
  for x in xs {
    parts.push(x.to_string())
  }
  parts.join(",")
}

///|
fn clamp_i(x : Int32, lo : Int32, hi : Int32) -> Int32 {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
  }
}

///|
fn bool_text(b : Bool) -> String {
  if b {
    "true"
  } else {
    "false"
  }
}

///|
fn weave_of(warp : Bool) -> String {
  if warp {
    "warp"
  } else {
    "weft"
  }
}

///|
fn cell_json(
  r : Int32,
  c : Int32,
  kind : String,
  tint : Int32,
  warp : Bool,
  label : String,
  small : String,
  expr : String,
) -> Json {
  obj([
    ("r", jint(r)),
    ("c", jint(c)),
    ("kind", Json::string(kind)),
    ("tint", jint(tint)),
    ("weave", Json::string(weave_of(warp))),
    ("label", Json::string(label)),
    ("small", Json::string(small)),
    ("expr", Json::string(expr)),
  ])
}

///|
priv struct View {
  grid_rows : Int32
  grid_cols : Int32
  cells : Array[Json]
  exprs : Array[String]
  punch : Array[Int32]
  shape : String
  tile : String
  stride : String
  meta : String
  bank_check : Bool
}

///|
fn view_tile(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  swizzled : Bool,
  bank_check : Bool,
) -> View raise {
  let arr = @arrange.Arrange::from_shape([rows, cols]).tile([tile_r, tile_c])
  let out_c = cols / tile_c
  let sw = @layout.Swizzle::new(1, 1, 1)
  let cells : Array[Json] = []
  let exprs : Array[String] = []
  for r in 0..<rows {
    for c in 0..<cols {
      let tile = r / tile_r * out_c + c / tile_c
      let coord : Array[Int32] = [
        r / tile_r,
        r % tile_r,
        c / tile_c,
        c % tile_c,
      ]
      let (off, valid) = arr.resolve(coord)
      if swizzled {
        let addr = sw.apply(off)
        let bank = addr % 4
        let expr = "Swizzle(1, 1, 1).apply(" +
          off.to_string() +
          ") = " +
          addr.to_string()
        let warp = (addr + r + c) % 2 == 0
        cells.push(
          cell_json(
            r,
            c,
            "n",
            bank,
            warp,
            addr.to_string(),
            "B" + bank.to_string(),
            expr,
          ),
        )
        exprs.push(expr)
      } else {
        let inner_idx = r % tile_r * tile_c + c % tile_c
        let tag = "T" + tile.to_string() + "·" + inner_idx.to_string()
        let expr = "resolve([" +
          csv(coord) +
          "]) = (" +
          off.to_string() +
          ", " +
          bool_text(valid) +
          ")"
        let warp = (r + c) % 4 < 2
        cells.push(
          cell_json(r, c, "n", tile % 4, warp, off.to_string(), tag, expr),
        )
        exprs.push(expr)
      }
    }
  }
  let punch : Array[Int32] = []
  for c in 0..<cols {
    let off = c
    let value = if swizzled { sw.apply(off) } else { off }
    punch.push(value % 16)
  }
  let view : View = {
    grid_rows: rows,
    grid_cols: cols,
    cells,
    exprs,
    punch,
    shape: csv([rows, cols]) + " → " + csv(arr.shape()),
    tile: tile_r.to_string() + " × " + tile_c.to_string(),
    stride: "row " +
    (tile_r * cols).to_string() +
    " / col " +
    tile_c.to_string(),
    meta: if swizzled {
      "swizzled heddles · 4 banks"
    } else {
      "twin twill · tile colors"
    },
    bank_check,
  }
  view
}

///|
fn view_slide(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  hr : Int32,
  hc : Int32,
  bank_check : Bool,
) -> View raise {
  let arr = @arrange.Arrange::from_shape([rows, cols]).slide(
    window=[tile_r, tile_c],
    stride=[1, tile_c],
    dilation=[1, 1],
  )
  let out_r = rows - tile_r + 1
  let out_c = cols / tile_c
  let win_r = clamp_i(hr, 0, out_r - 1)
  let win_c = hc / tile_c
  let cells : Array[Json] = []
  let exprs : Array[String] = []
  for r in 0..<rows {
    for c in 0..<cols {
      let group = (clamp_i(r, 0, out_r - 1) * out_c + c / tile_c) % 4
      let own_r = clamp_i(r, 0, out_r - 1)
      let own_c = c / tile_c
      let coord : Array[Int32] = [own_r, r - own_r, own_c, c % tile_c]
      let (off, valid) = arr.resolve(coord)
      let in_win = r >= win_r && r < win_r + tile_r && c / tile_c == win_c
      let expr = "resolve([" +
        csv(coord) +
        "]) = (" +
        off.to_string() +
        ", " +
        bool_text(valid) +
        ")"
      let kind = if in_win { "w" } else { "o" }
      let tag = "W" + (own_r * out_c + own_c).to_string()
      let warp = if in_win { true } else { (r + c) % 4 < 2 }
      cells.push(cell_json(r, c, kind, group, warp, off.to_string(), tag, expr))
      exprs.push(expr)
    }
  }
  let punch : Array[Int32] = []
  for c in 0..<cols {
    punch.push(c % 16)
  }
  let view : View = {
    grid_rows: rows,
    grid_cols: cols,
    cells,
    exprs,
    punch,
    shape: csv([rows, cols]) + " → " + csv(arr.shape()),
    tile: "window " + tile_r.to_string() + " × " + tile_c.to_string(),
    stride: "stride 1," + tile_c.to_string() + " / dilation 1,1",
    meta: "lifted window · plain ground",
    bank_check,
  }
  view
}

///|
fn view_pad(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  bank_check : Bool,
) -> View raise {
  let arr = @arrange.Arrange::from_shape([rows, cols]).pad(
    before=[1, 1],
    after=[1, 1],
    mode=@arrange.PadMode::Mask,
  )
  let grid_rows = rows + 2
  let grid_cols = cols + 2
  let cells : Array[Json] = []
  let exprs : Array[String] = []
  for r in 0..<grid_rows {
    for c in 0..<grid_cols {
      let (off, valid) = arr.resolve([r, c])
      let expr = "resolve([" +
        r.to_string() +
        ", " +
        c.to_string() +
        "]) = (" +
        off.to_string() +
        ", " +
        bool_text(valid) +
        ")"
      if valid {
        let rr = r - 1
        let cc = c - 1
        let tile = rr / tile_r * (cols / tile_c) + cc / tile_c
        let warp = (rr + cc) % 4 < 2
        cells.push(
          cell_json(
            r,
            c,
            "n",
            tile % 4,
            warp,
            off.to_string(),
            "T" + tile.to_string(),
            expr,
          ),
        )
      } else {
        cells.push(cell_json(r, c, "v", -1, true, "MASK", "", expr))
      }
      exprs.push(expr)
    }
  }
  let punch : Array[Int32] = []
  for c in 0..<cols {
    let (off, _) = arr.resolve([1, c + 1])
    punch.push(off % 16)
  }
  let view : View = {
    grid_rows,
    grid_cols,
    cells,
    exprs,
    punch,
    shape: csv([rows, cols]) + " → " + csv(arr.shape()),
    tile: "Mask · 1 halo",
    stride: "virtual halo / zero fill",
    meta: "raw selvedge · masked ends",
    bank_check,
  }
  view
}
