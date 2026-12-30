// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn view_for(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  mode : String,
  hr : Int32,
  hc : Int32,
  bank_check : Bool,
) -> View raise {
  match mode {
    "slide" => view_slide(rows, cols, tile_r, tile_c, hr, hc, bank_check)
    "pad" => view_pad(rows, cols, tile_r, tile_c, bank_check)
    "swizzle" => view_tile(rows, cols, tile_r, tile_c, true, bank_check)
    _ => view_tile(rows, cols, tile_r, tile_c, false, bank_check)
  }
}

///|
fn build_wgsl(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  staged : Bool,
  swizzled : Bool,
) -> String raise {
  let spec = if swizzled {
    @kernel.gemm_spec(
      "tile_kernel",
      m=rows,
      n=cols,
      k=4,
      block_m=tile_r,
      block_n=tile_c,
      staged~,
      stages=2,
      swizzle=@layout.Swizzle::new(1, 1, 1),
    )
  } else {
    @kernel.gemm_spec(
      "tile_kernel",
      m=rows,
      n=cols,
      k=4,
      block_m=tile_r,
      block_n=tile_c,
      staged~,
      stages=2,
    )
  }
  @moontile.emit_wgsl(spec)
}

///|
fn valid_request(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  mode : String,
) -> String {
  if rows < 2 || rows > 8 || cols < 2 || cols > 16 {
    return "base shape must be within 2..8 × 2..16"
  }
  if tile_r < 1 || tile_c < 1 || tile_r > rows || tile_c > cols {
    return "tile must fit inside the base shape"
  }
  if rows % tile_r != 0 || cols % tile_c != 0 {
    return "tile dims must divide the base shape"
  }
  if !(mode == "tile" || mode == "slide" || mode == "pad" || mode == "swizzle") {
    return "unknown arrangement mode"
  }
  ""
}

///|
fn studio_response(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  mode : String,
  staged : Bool,
  hr : Int32,
  hc : Int32,
) -> Json raise {
  let sw = @layout.Swizzle::new(1, 1, 1)
  let cube = @layout.Cube::new(@layout.compact([rows, cols]), swizzle=sw)
  let bank_check = @layout.verify_bank_conflict_free(
    cube,
    banks=4,
    group_size=4,
  )
  let v = view_for(rows, cols, tile_r, tile_c, mode, hr, hc, bank_check)
  let h_r = clamp_i(hr, 0, v.grid_rows - 1)
  let h_c = clamp_i(hc, 0, v.grid_cols - 1)
  let selected = v.exprs[h_r * v.grid_cols + h_c]
  let wgsl = build_wgsl(rows, cols, tile_r, tile_c, staged, mode == "swizzle")
  let wgsl_lines = wgsl.split("\n").count()
  let spec_tier = if staged { "Staged(stages=2)" } else { "Auto(block)" }
  let spec = obj([
    ("tier", Json::string(spec_tier)),
    (
      "workgroup",
      Json::string(tile_r.to_string() + " × " + tile_c.to_string() + " × 1"),
    ),
    (
      "op",
      Json::string(
        "Gemm(m=" + rows.to_string() + ", n=" + cols.to_string() + ", k=4)",
      ),
    ),
  ])
  obj([
    ("ok", Json::boolean(true)),
    ("mode", Json::string(mode)),
    ("grid_rows", jint(v.grid_rows)),
    ("grid_cols", jint(v.grid_cols)),
    ("cells", Json::array(v.cells)),
    ("punch", jints(v.punch)),
    ("shape", Json::string(v.shape)),
    ("tile", Json::string(v.tile)),
    ("stride", Json::string(v.stride)),
    ("meta", Json::string(v.meta)),
    ("bank_check", Json::boolean(v.bank_check)),
    ("hover", obj([("r", jint(h_r)), ("c", jint(h_c))])),
    ("readout", Json::string(selected)),
    ("wgsl", Json::string(wgsl)),
    ("wgsl_lines", jint(wgsl_lines)),
    ("spec", spec),
  ])
}

///|
#export_name("moontile_studio")
pub fn studio(
  rows : Int32,
  cols : Int32,
  tile_r : Int32,
  tile_c : Int32,
  mode : String,
  staged : Bool,
  hr : Int32,
  hc : Int32,
) -> String {
  let problem = valid_request(rows, cols, tile_r, tile_c, mode)
  if problem != "" {
    return obj([("ok", Json::boolean(false)), ("error", Json::string(problem))]).stringify()
  }
  let outcome : Result[Json, String] = Ok(
    studio_response(rows, cols, tile_r, tile_c, mode, staged, hr, hc),
  ) catch {
    err => Err(err.to_string())
  }
  match outcome {
    Ok(j) => j.stringify()
    Err(msg) =>
      obj([("ok", Json::boolean(false)), ("error", Json::string(msg))]).stringify()
  }
}
