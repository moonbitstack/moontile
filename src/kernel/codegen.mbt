// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn parse_attr_block(raw : String) -> Array[Int32] raise Refused {
  let block : Array[Int32] = []
  let trimmed = raw.trim()
  let inner = if trimmed.has_prefix("[") && trimmed.has_suffix("]") {
    trimmed[1:trimmed.length() - 1].to_owned()
  } else {
    trimmed.to_owned()
  }
  for item in inner.split(",") {
    let t = item.trim().to_owned()
    if !t.is_empty() {
      let n = @string.parse_int(t) catch {
        _ => raise Refused::InvalidSpec("invalid block dim: " + t)
      }
      block.push(n)
    }
  }
  if block.is_empty() {
    block.push(16)
  }
  block
}

///|
/// Parse `#tile.kernel(...)` attributes from MoonBit source using `moonast/gen`
/// and `moonast/attr`.
pub fn parse_tile_decls(
  file : String,
  source : String,
) -> Array[(String, TileAttr)] raise {
  let decls = @gen.read(file, source)
  let spec = @attr.Spec::new("tile.kernel")
    .optional("tier", Str)
    .optional("block", Str)
    .optional("stages", Str)
  let out : Array[(String, TileAttr)] = []
  for decl in decls {
    if @attr.find(decl.attrs(), "tile.kernel") is Some(attr) {
      let bound = spec.bind(attr, file~)
      let tier = bound.str("tier").unwrap_or("auto")
      let block = match bound.str("block") {
        Some(b) => parse_attr_block(b)
        None => [16]
      }
      let stages = match bound.str("stages") {
        Some(s) =>
          @string.parse_int(s) catch {
            _ => raise Refused::InvalidSpec("invalid stages: " + s)
          }
        None => 1
      }
      out.push((decl.name(), { tier, block, stages, }))
    }
  }
  out
}

///|
/// `moonast/gen` code generator emitting `TileAttr` metadata helpers for
/// `#tile.kernel(...)`-annotated functions.
pub struct TileKernelGenerator {}

///|
pub impl @gen.Generator for TileKernelGenerator with fn name(_self) {
  "moontile"
}

///|
pub impl @gen.Generator for TileKernelGenerator with fn generate(_self, decls) {
  let spec = @attr.Spec::new("tile.kernel")
    .optional("tier", Str)
    .optional("block", Str)
    .optional("stages", Str)
  let pieces : Array[@quote.Code] = []
  for decl in decls {
    if @attr.find(decl.attrs(), "tile.kernel") is Some(attr) {
      let bound = spec.bind(attr, file=decl.file())
      let tier = bound.str("tier").unwrap_or("auto")
      let block = match bound.str("block") {
        Some(b) => parse_attr_block(b)
        None => [16]
      }
      let stages = match bound.str("stages") {
        Some(s) =>
          @string.parse_int(s) catch {
            _ => raise Refused::InvalidSpec("invalid stages: " + s)
          }
        None => 1
      }
      let dims = block.map(d => d.to_string()).join(", ")
      let fn_name = decl.name() + "_tile_attr"
      let tmpl = @quote.items(
          "pub fn $fn_name() -> TileAttr { { tier: $tier, block: [" +
          dims +
          "], stages: $stages } }",
        )
        .set("fn_name", @quote.ident(fn_name))
        .set("tier", @quote.string(tier))
        .set("stages", @quote.int(stages))
      pieces.push(tmpl.render())
    }
  }
  @quote.join(pieces)
}

///|
/// Render MoonBit `TileAttr` helpers for `#tile.kernel(...)` annotations in
/// `source` via `moonast/gen`.
pub fn generate_kernel_specs(file : String, source : String) -> String raise {
  @gen.render(TileKernelGenerator::{ }, [(file, source)])
}
