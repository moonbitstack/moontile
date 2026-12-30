// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Triton-style block pointer descriptor addressing a strided 2D tile window.
#derive(Eq, @debug.Debug)
pub(all) struct BlockPtr {
  /// Input/output buffer index in `KernelSpec.inputs` / `outputs`.
  buffer : Int32
  /// Full matrix shape `(rows, cols)`.
  shape : (Int32, Int32)
  /// Row/col strides `(stride_r, stride_c)`.
  strides : (Int32, Int32)
  /// Starting tile offsets `(off_r, off_c)`.
  offsets : (Int32, Int32)
  /// Tile block shape `(block_r, block_c)`.
  block_shape : (Int32, Int32)
  /// Memory layout order (`(1, 0)` for row-major, `(0, 1)` for col-major).
  order : (Int32, Int32)
}

///|
/// Structured SSA statements inside a `TileProgram`.
#derive(Eq, @debug.Debug)
pub(all) enum TileStmt {
  /// Declare a block pointer referencing `buffer`.
  MakeBlockPtr(id~ : Int32, ptr~ : BlockPtr)
  /// Advance an existing block pointer by `(dr, dc)`.
  AdvancePtr(ptr_id~ : Int32, dr~ : Int32, dc~ : Int32)
  /// Load a masked tile from `ptr_id` into register tile `dst`, filling out-of-bounds with `other`.
  Load(dst~ : Int32, ptr_id~ : Int32, other~ : Double)
  /// Store register tile `src` back through `ptr_id` with boundary masking.
  Store(ptr_id~ : Int32, src~ : Int32)
  /// Tile matrix multiply-accumulate `dst = lhs * rhs + acc`.
  Dot(dst~ : Int32, lhs~ : Int32, rhs~ : Int32, acc~ : Int32)
  /// Apply an elementwise operator to register tile `src` (and optional `rhs`) into `dst`.
  Elem(dst~ : Int32, op~ : ElemOp, lhs~ : Int32, rhs~ : Int32)
  /// Conditional select `dst = cond ? a : b` where `cond > 0.0` is true.
  Where(dst~ : Int32, cond~ : Int32, a~ : Int32, b~ : Int32)
  /// Axial reduction over register tile `src` into `dst`.
  Reduce(dst~ : Int32, src~ : Int32, kind~ : ReduceKind, axis~ : Int32)
  /// Structured software-pipelined loop `for iter in 0..<trips`.
  ScfFor(trips~ : Int32, num_stages~ : Int32, body~ : Array[TileStmt])
}

///|
/// Portable Triton-style SPMD block-pointer tile program IR.
#derive(Eq, @debug.Debug)
pub(all) struct TileProgram {
  name : String
  /// Number of input buffers expected.
  num_inputs : Int32
  /// Output buffer element length.
  out_len : Int32
  /// Logical tile shape `(block_r, block_c)`.
  block : (Int32, Int32)
  /// Pipeline stage count for software pipelining.
  num_stages : Int32
  /// Statements executed per program instance.
  stmts : Array[TileStmt]
}

///|
/// Create an empty `TileProgram` builder.
pub fn TileProgram::new(
  name : String,
  num_inputs~ : Int32,
  out_len~ : Int32,
  block~ : (Int32, Int32) = (16, 16),
  num_stages~ : Int32 = 2,
) -> TileProgram {
  let br = if block.0 <= 0 { 16 } else { block.0 }
  let bc = if block.1 <= 0 { 16 } else { block.1 }
  let ns = if num_stages <= 0 { 1 } else { num_stages }
  { name, num_inputs, out_len, block: (br, bc), num_stages: ns, stmts: [], }
}

///|
/// Symbolic program axis id helper (`0`, `1`, or `2`).
pub fn program_id(axis : Int32) -> Int32 {
  if axis < 0 {
    0
  } else if axis > 2 {
    2
  } else {
    axis
  }
}

///|
/// Construct a `BlockPtr` with default row-major order `(1, 0)`.
pub fn make_block_ptr(
  buffer : Int32,
  shape~ : (Int32, Int32),
  strides~ : (Int32, Int32),
  offsets~ : (Int32, Int32) = (0, 0),
  block_shape~ : (Int32, Int32) = (16, 16),
  order~ : (Int32, Int32) = (1, 0),
) -> BlockPtr {
  { buffer, shape, strides, offsets, block_shape, order, }
}

///|
/// Advance a `BlockPtr` by `(dr, dc)` elements.
pub fn advance(ptr : BlockPtr, dr : Int32, dc : Int32) -> BlockPtr {
  { ..ptr, offsets: (ptr.offsets.0 + dr, ptr.offsets.1 + dc), }
}

///|
/// Emit a `MakeBlockPtr` statement into the program.
pub fn TileProgram::add_ptr(
  self : TileProgram,
  id : Int32,
  ptr : BlockPtr,
) -> TileProgram {
  self.stmts.push(MakeBlockPtr(id~, ptr~))
  self
}

///|
/// Emit an `AdvancePtr` statement.
pub fn TileProgram::advance_ptr(
  self : TileProgram,
  ptr_id : Int32,
  dr : Int32,
  dc : Int32,
) -> TileProgram {
  self.stmts.push(AdvancePtr(ptr_id~, dr~, dc~))
  self
}

///|
/// Emit a masked tile load (`tl_load`).
pub fn TileProgram::tl_load(
  self : TileProgram,
  dst : Int32,
  ptr_id : Int32,
  other~ : Double = 0.0,
) -> TileProgram {
  self.stmts.push(Load(dst~, ptr_id~, other~))
  self
}

///|
/// Emit a masked tile store (`tl_store`).
pub fn TileProgram::tl_store(
  self : TileProgram,
  ptr_id : Int32,
  src : Int32,
) -> TileProgram {
  self.stmts.push(Store(ptr_id~, src~))
  self
}

///|
/// Emit a tile matrix multiply-accumulate (`tl_dot`).
pub fn TileProgram::tl_dot(
  self : TileProgram,
  dst : Int32,
  lhs : Int32,
  rhs : Int32,
  acc~ : Int32 = -1,
) -> TileProgram {
  self.stmts.push(Dot(dst~, lhs~, rhs~, acc~))
  self
}

///|
/// Emit a tile elementwise op (`tl_elem`).
pub fn TileProgram::tl_elem(
  self : TileProgram,
  dst : Int32,
  op : ElemOp,
  lhs : Int32,
  rhs~ : Int32 = -1,
) -> TileProgram {
  self.stmts.push(Elem(dst~, op~, lhs~, rhs~))
  self
}

///|
/// Emit a conditional tile select (`tl_where`).
pub fn TileProgram::tl_where(
  self : TileProgram,
  dst : Int32,
  cond : Int32,
  a : Int32,
  b : Int32,
) -> TileProgram {
  self.stmts.push(Where(dst~, cond~, a~, b~))
  self
}

///|
/// Emit an axial tile reduction (`tl_reduce`).
pub fn TileProgram::tl_reduce(
  self : TileProgram,
  dst : Int32,
  src : Int32,
  kind : ReduceKind,
  axis~ : Int32 = 1,
) -> TileProgram {
  self.stmts.push(Reduce(dst~, src~, kind~, axis~))
  self
}

///|
/// Emit a structured software-pipelined loop (`scf_for`).
pub fn TileProgram::scf_for(
  self : TileProgram,
  trips : Int32,
  body : Array[TileStmt],
  num_stages? : Int32,
) -> TileProgram {
  let ns = match num_stages {
    Some(n) => if n <= 0 { 1 } else { n }
    None => self.num_stages
  }
  self.stmts.push(ScfFor(trips~, num_stages=ns, body~))
  self
}

///|
/// Wrap a `TileProgram` into a portable `KernelSpec`.
pub fn TileProgram::to_spec(
  self : TileProgram,
  input_lens : Array[Int32],
  staged~ : Bool = true,
  swizzle? : @layout.Swizzle,
) -> KernelSpec {
  let inputs : Array[BufferDesc] = []
  for i, len in input_lens {
    inputs.push({ name: "in\{i}", len, read_only: true, })
  }
  let tier = if staged {
    Staged(
      block=[self.block.0, self.block.1],
      stages=self.num_stages,
      shared_bytes=self.block.0 * self.block.1 * 8,
      swizzle~,
    )
  } else {
    Auto(block=[self.block.0, self.block.1])
  }
  {
    name: self.name,
    tier,
    op: Program(self),
    inputs,
    outputs: [{ name: "out", len: self.out_len, read_only: false, }],
    workgroup: (self.block.0, self.block.1, 1),
  }
}
