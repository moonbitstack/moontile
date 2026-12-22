// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn resolve_index_map(
  arrange : @arrange.Arrange,
) -> (Array[Int32], Int32) raise Refused {
  let shape = arrange.shape()
  let rank = shape.length()
  let total = arrange.size()
  let coord = Array::make(rank, 0)
  let index_map = Array::make(total, -1)
  let mut max_base : Int32 = 0
  for linear in 0..<total {
    let mut rem = linear
    let mut axis = rank - 1
    while axis >= 0 {
      let dim = shape[axis]
      coord[axis] = rem % dim
      rem = rem / dim
      axis = axis - 1
    }
    let (offset, valid) = arrange.resolve(coord) catch {
      err => raise Refused::InvalidSpec(err.message())
    }
    if valid && offset >= 0 {
      index_map[linear] = offset
      if offset + 1 > max_base {
        max_base = offset + 1
      }
    }
  }
  (index_map, if max_base < 1 { 1 } else { max_base })
}

///|
fn is_binary_elem(op : ElemOp) -> Bool {
  match op {
    Add | Sub | Mul | Div => true
    Relu | Scale(_) | Fma(_, _) => false
  }
}

///|
/// Construct a fused gather + elementwise kernel specification from an
/// `@arrange.Arrange` spatial mapping (zero intermediate buffer materialization).
pub fn reindex_spec(
  name : String,
  arrange : @arrange.Arrange,
  op : ElemOp,
  block~ : Int32 = 64,
  staged~ : Bool = false,
) -> KernelSpec raise Refused {
  let (index_map, src_len) = resolve_index_map(arrange)
  let out_len = index_map.length()
  let wg = if block <= 0 { 64 } else { block }
  let tier = if staged {
    Staged(block=[wg], stages=1, shared_bytes=wg * 8, swizzle=None)
  } else {
    Auto(block=[wg])
  }
  let inputs : Array[BufferDesc] = if is_binary_elem(op) {
    [
      { name: "src", len: src_len, read_only: true, },
      { name: "rhs", len: out_len, read_only: true, },
    ]
  } else {
    [{ name: "src", len: src_len, read_only: true, }]
  }
  {
    name,
    tier,
    op: Reindex(out_len~, index_map~, op~),
    inputs,
    outputs: [{ name: "out", len: out_len, read_only: false, }],
    workgroup: (wg, 1, 1),
  }
}

///|
/// Construct a fused gather + elementwise + row-wise reduction kernel
/// specification from an `@arrange.Arrange` mapping.
pub fn reindex_reduce_spec(
  name : String,
  arrange : @arrange.Arrange,
  rows~ : Int32,
  cols~ : Int32,
  op : ElemOp,
  reduce : ReduceKind,
  staged~ : Bool = true,
) -> KernelSpec raise Refused {
  if rows <= 0 || cols <= 0 {
    raise Refused::InvalidSpec(
      "reindex_reduce_spec requires positive rows and cols",
    )
  }
  if rows * cols != arrange.size() {
    raise Refused::InvalidSpec(
      "rows * cols (\{rows * cols}) must equal arrange.size() (\{arrange.size()})",
    )
  }
  let (index_map, src_len) = resolve_index_map(arrange)
  let wg = if cols < 64 { cols } else { 64 }
  let tier = if staged {
    Staged(block=[wg], stages=1, shared_bytes=cols * 8, swizzle=None)
  } else {
    Auto(block=[wg])
  }
  let inputs : Array[BufferDesc] = if is_binary_elem(op) {
    [
      { name: "src", len: src_len, read_only: true, },
      { name: "rhs", len: rows * cols, read_only: true, },
    ]
  } else {
    [{ name: "src", len: src_len, read_only: true, }]
  }
  {
    name,
    tier,
    op: ReindexReduce(rows~, cols~, index_map~, op~, reduce~),
    inputs,
    outputs: [{ name: "out", len: rows, read_only: false, }],
    workgroup: (wg, 1, 1),
  }
}
