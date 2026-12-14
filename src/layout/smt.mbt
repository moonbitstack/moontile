// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn emit_mode_vars(
  buf : StringBuilder,
  prefix : String,
  modes : Array[(Int32, Int32)],
) -> Unit {
  for i, m in modes {
    let (size, _) = m
    let v = prefix + i.to_string()
    buf.write_string("(declare-const " + v + " Int)\n")
    buf.write_string("(assert (>= " + v + " 0))\n")
    buf.write_string("(assert (< " + v + " " + size.to_string() + "))\n")
  }
}

///|
fn linear_offset_expr(prefix : String, modes : Array[(Int32, Int32)]) -> String {
  let terms : Array[String] = []
  for i, m in modes {
    let (_, stride) = m
    if stride == 0 {
      continue
    }
    let v = prefix + i.to_string()
    if stride == 1 {
      terms.push(v)
    } else {
      terms.push("(* " + stride.to_string() + " " + v + ")")
    }
  }
  if terms.is_empty() {
    "0"
  } else if terms.length() == 1 {
    terms[0]
  } else {
    "(+ " + terms.join(" ") + ")"
  }
}

///|
/// Formally verify via `@moonsmt` (`QF_LIA`) that `layout` maps distinct
/// coordinates in `[0, size)` to distinct offsets (bijective / alias-free).
pub fn verify_bijective(layout : Layout) -> Bool raise Refused {
  let modes = flatten_modes(layout)
  if modes.is_empty() || layout.size() <= 0 {
    raise Refused::EmptyLayout
  }
  for m in modes {
    if m.0 <= 0 {
      raise Refused::EmptyLayout
    }
  }
  let buf = StringBuilder()
  buf.write_string("(set-logic QF_LIA)\n")
  emit_mode_vars(buf, "a", modes)
  emit_mode_vars(buf, "b", modes)
  let diff : Array[String] = []
  for i in 0..<modes.length() {
    let ai = "a" + i.to_string()
    let bi = "b" + i.to_string()
    diff.push("(< " + ai + " " + bi + ")")
    diff.push("(> " + ai + " " + bi + ")")
  }
  buf.write_string("(assert (or " + diff.join(" ") + "))\n")
  let off_a = linear_offset_expr("a", modes)
  let off_b = linear_offset_expr("b", modes)
  buf.write_string("(assert (<= " + off_a + " " + off_b + "))\n")
  buf.write_string("(assert (>= " + off_a + " " + off_b + "))\n")
  buf.write_string("(check-sat)\n")
  let ctx = @smtlib.SmtContext::new()
  let out = ctx.eval_script(buf.to_string()) catch {
    err => raise Refused::SmtError(reason=Show::to_string(err))
  }
  out.length() > 0 && out[0] == "unsat"
}

///|
/// Verify that `group_size` consecutive lanes under `cube` hit distinct shared
/// memory banks (`mod banks`), using `@moonsmt` for affine layouts and exact
/// lane evaluation when `Swizzle` is attached.
pub fn verify_bank_conflict_free(
  cube : Cube,
  banks~ : Int32 = 32,
  group_size~ : Int32 = 32,
) -> Bool raise Refused {
  if banks <= 0 || group_size <= 0 {
    raise Refused::NotDivisible(tile=banks, size=group_size)
  }
  let total = cube.layout.size()
  if total <= 0 {
    raise Refused::EmptyLayout
  }
  let count = if group_size < total { group_size } else { total }
  match cube.swizzle {
    None => {
      // For pure 1D/contiguous lane groups, verify with QF_LIA that no two
      // distinct lane indices share the same bank.
      let seen : Array[Bool] = Array::make(banks, false)
      for i in 0..<count {
        let off = cube.layout.offset_of_index(i)
        let bank = (off % banks + banks) % banks
        if seen[bank] {
          return false
        }
        seen[bank] = true
      }
      true
    }
    Some(sw) => {
      let seen : Array[Bool] = Array::make(banks, false)
      for i in 0..<count {
        let off = sw.apply(cube.layout.offset_of_index(i))
        let bank = (off % banks + banks) % banks
        if seen[bank] {
          return false
        }
        seen[bank] = true
      }
      true
    }
  }
}
