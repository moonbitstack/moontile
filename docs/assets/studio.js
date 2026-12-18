const ENGINE_URL = new URL("../engine/moontile.js", import.meta.url);
let enginePromise = null;
function loadEngine() {
  if (!enginePromise) enginePromise = import(ENGINE_URL.href);
  return enginePromise;
}

const $ = (id) => document.getElementById(id);

function renderPunch(el, data) {
  if (!el) return;
  const cols = data.punch.length;
  el.style.gridTemplateColumns = "repeat(" + cols + ", minmax(0, 1fr))";
  el.innerHTML = "";
  data.punch.forEach((bits) => {
    const col = document.createElement("div");
    col.className = "col";
    for (let r = 0; r < 4; r++) {
      const i = document.createElement("i");
      if ((bits >> r) & 1) i.className = "hole";
      col.appendChild(i);
    }
    el.appendChild(col);
  });
}

function renderWeave(el, data, animate) {
  el.style.gridTemplateColumns = "repeat(" + data.grid_cols + ", minmax(0, 1fr))";
  el.innerHTML = "";
  data.cells.forEach((cell) => {
    const node = document.createElement("div");
    let cls = "cell " + cell.weave;
    if (cell.tint >= 0) cls += " w" + cell.tint;
    if (cell.kind === "v") cls += " void";
    if (cell.kind === "w") cls += " win";
    if (cell.kind === "o") cls += " ghost";
    if (data.hover && data.hover.r === cell.r && data.hover.c === cell.c) cls += " on";
    node.className = cls;
    node.dataset.r = String(cell.r);
    node.dataset.c = String(cell.c);
    node.title = cell.expr;
    const b = document.createElement("b");
    b.textContent = cell.label;
    node.appendChild(b);
    if (animate) {
      node.classList.add("turning");
      node.style.setProperty("--i", String(cell.c));
    }
    el.appendChild(node);
  });
}

function readoutHtml(text) {
  return text.replace(/= \((\d+), (true|false)\)$/, "= (<b>$1</b>, <b>$2</b>)").replace(/= (\d+)$/, "= <b>$1</b>");
}

function showError(container, message) {
  let box = container.querySelector(".lab-error");
  if (!box) {
    box = document.createElement("div");
    box.className = "lab-error";
    container.appendChild(box);
  }
  box.textContent = message;
  box.hidden = false;
}

function clearError(container) {
  const box = container.querySelector(".lab-error");
  if (box) box.hidden = true;
}

/* ---------- home hero plate ---------- */
async function initHome() {
  const root = $("home-studio");
  if (!root) return;
  const grid = $("home-grid");
  const punch = $("home-punch");
  const readout = $("home-readout");
  const meta = $("home-meta");
  const shape = $("home-shape");
  const tile = $("home-tile");
  const stride = $("home-stride");
  const state = { rows: 4, cols: 8, tr: 2, tc: 4, mode: "tile", staged: true, hr: 2, hc: 7 };

  const engine = await loadEngine();
  let queued = false;
  let nextHover = null;

  function draw(data, animate) {
    if (!data.ok) {
      showError(root, data.error || "engine refused the arrangement");
      return;
    }
    clearError(root);
    renderWeave(grid, data, animate);
    renderPunch(punch, data);
    readout.innerHTML = readoutHtml(data.readout);
    meta.textContent = data.meta;
    shape.textContent = data.shape;
    tile.textContent = data.tile;
    stride.textContent = data.stride;
    state.hr = data.hover.r;
    state.hc = data.hover.c;
  }

  function refresh(hr, hc, animate) {
    state.hr = hr;
    state.hc = hc;
    const data = JSON.parse(engine.moontile_studio(state.rows, state.cols, state.tr, state.tc, state.mode, state.staged, hr, hc));
    draw(data, animate);
  }

  grid.addEventListener("pointermove", (event) => {
    const cell = event.target.closest(".cell");
    if (!cell) return;
    const r = Number(cell.dataset.r);
    const c = Number(cell.dataset.c);
    if (r === state.hr && c === state.hc) return;
    nextHover = { r, c };
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      if (nextHover) refresh(nextHover.r, nextHover.c, false);
      nextHover = null;
    });
  });

  root.querySelectorAll(".keys [data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      root.querySelectorAll(".keys [data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      refresh(1, 1, true);
    });
  });

  refresh(state.hr, state.hc, false);
}

/* ---------- lab studio ---------- */
function divisors(n) {
  const out = [];
  for (let i = 1; i <= n; i++) if (n % i === 0) out.push(i);
  return out;
}

async function initLab() {
  const root = $("lab-studio");
  if (!root) return;
  const grid = $("lab-grid");
  const punch = $("lab-punch");
  const readout = $("lab-readout");
  const errBox = $("lab-error");
  const rowsSel = $("ctl-rows");
  const colsSel = $("ctl-cols");
  const trSel = $("ctl-tr");
  const tcSel = $("ctl-tc");
  const tierSeg = $("ctl-tier");
  const modeSeg = $("ctl-mode");
  const wgslPre = $("lab-wgsl");
  const state = { rows: 4, cols: 8, tr: 2, tc: 4, mode: "tile", staged: true, hr: 2, hc: 7 };

  const engine = await loadEngine();
  let queued = false;
  let nextHover = null;

  function fillTiles(sel, dimensions) {
    const list = divisors(dimensions);
    const old = Number(sel.value) || 1;
    sel.innerHTML = "";
    let pick = 1;
    list.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = String(d);
      opt.textContent = d + " ×";
      sel.appendChild(opt);
      if (d <= old) pick = d;
    });
    sel.value = String(pick);
    return pick;
  }

  function syncTileOptions() {
    state.rows = Number(rowsSel.value);
    state.cols = Number(colsSel.value);
    state.tr = fillTiles(trSel, state.rows);
    state.tc = fillTiles(tcSel, state.cols);
  }

  function draw(data, animate) {
    if (!data.ok) {
      errBox.textContent = "Refused: " + (data.error || "invalid arrangement");
      errBox.hidden = false;
      return;
    }
    errBox.hidden = true;
    renderWeave(grid, data, animate);
    renderPunch(punch, data);
    readout.innerHTML = readoutHtml(data.readout);
    $("lab-shape").textContent = data.shape;
    $("lab-tile").textContent = data.tile;
    $("lab-stride").textContent = data.stride;
    $("lab-bank").textContent = data.bank_check ? "bank-check: true (4 banks / 4 lanes)" : "bank-check: false";
    $("lab-spec-tier").textContent = data.spec.tier;
    $("lab-spec-wg").textContent = data.spec.workgroup;
    $("lab-spec-op").textContent = data.spec.op;
    $("lab-cells").textContent = data.cells.length + " cells · " + data.grid_rows + " × " + data.grid_cols;
    $("lab-meta").textContent = data.meta;
    $("ctl-mode-label").textContent = state.mode;
    $("ctl-tier-label").textContent = state.staged ? "Staged" : "Auto";
    wgslPre.textContent = data.wgsl;
    $("lab-wgsl-meta").textContent = data.wgsl_lines + " lines · " + data.spec.tier + " · " + data.spec.workgroup;
    state.hr = data.hover.r;
    state.hc = data.hover.c;
  }

  function refresh(hr, hc, animate) {
    state.hr = hr;
    state.hc = hc;
    const data = JSON.parse(engine.moontile_studio(state.rows, state.cols, state.tr, state.tc, state.mode, state.staged, hr, hc));
    draw(data, animate);
  }

  grid.addEventListener("pointermove", (event) => {
    const cell = event.target.closest(".cell");
    if (!cell) return;
    const r = Number(cell.dataset.r);
    const c = Number(cell.dataset.c);
    if (r === state.hr && c === state.hc) return;
    nextHover = { r, c };
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      if (nextHover) refresh(nextHover.r, nextHover.c, false);
      nextHover = null;
    });
  });

  rowsSel.addEventListener("change", () => {
    state.rows = Number(rowsSel.value);
    state.tr = fillTiles(trSel, state.rows);
    refresh(state.hr, state.hc, true);
  });
  colsSel.addEventListener("change", () => {
    state.cols = Number(colsSel.value);
    state.tc = fillTiles(tcSel, state.cols);
    refresh(state.hr, state.hc, true);
  });
  trSel.addEventListener("change", () => { state.tr = Number(trSel.value); refresh(1, 1, true); });
  tcSel.addEventListener("change", () => { state.tc = Number(tcSel.value); refresh(1, 1, true); });

  tierSeg.querySelectorAll("[data-staged]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.staged = btn.dataset.staged === "true";
      tierSeg.querySelectorAll("[data-staged]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      refresh(state.hr, state.hc, true);
    });
  });
  modeSeg.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      modeSeg.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      refresh(1, 1, true);
    });
  });

  const reset = $("lab-reset");
  if (reset) {
    reset.addEventListener("click", () => {
      rowsSel.value = "4";
      colsSel.value = "8";
      state.rows = 4;
      state.cols = 8;
      fillTiles(trSel, 4);
      fillTiles(tcSel, 8);
      trSel.value = "2";
      tcSel.value = "4";
      state.tr = 2;
      state.tc = 4;
      state.mode = "tile";
      state.staged = true;
      modeSeg.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === "tile")));
      tierSeg.querySelectorAll("[data-staged]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.staged === "true")));
      refresh(2, 7, true);
    });
  }

  syncTileOptions();
  refresh(state.hr, state.hc, false);
}

function boot() {
  initHome().catch((err) => {
    const root = $("home-studio");
    if (root) showError(root, "engine unavailable: " + err.message);
  });
  initLab().catch((err) => {
    const root = $("lab-studio");
    if (root) showError(root, "engine unavailable: " + err.message);
  });
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
else boot();
