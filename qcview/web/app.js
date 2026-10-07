// Browser side of qcview: draws the molecule and forwards every edit to the Python server.
"use strict";

const $ = (id) => document.getElementById(id);
const SEL_COLOR = "#f59e0b";
const FRAG_COLOR = "#06b6d4";

let state = { file: null };
let selection = [];        // 0-based atom indices, in click order (max 4)
let currentTab = "bonds";
let measurement = null;    // {atoms, value, labels}
let hoverLabel = null;
let fragment = new Set();  // atoms moved by Move/Rotate fragment
let mouseMode = "select";  // select | move | rotate
let clickMods = { shift: false, ctrl: false };  // modifiers of the last mouse press

const viewer = $3Dmol.createViewer($("viewer"), { backgroundColor: "white", antialias: true });

// ------------------------------------------------------------------ server calls
async function api(path, body) {
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function run(path, body, { keepSelection = true, fit = false } = {}) {
  try {
    const next = await api(path, body);
    const atomCountChanged = !state.atoms || next.atoms?.length !== state.atoms.length;
    state = next;
    if (!keepSelection || atomCountChanged) { selection = []; fragment = new Set(); }
    selection = selection.filter((i) => i < (state.atoms?.length ?? 0));
    render(fit);
    return true;
  } catch (err) {
    toast(err.message, true);
    return false;
  }
}

// ------------------------------------------------------------------ helpers
const label = (i) => `${state.atoms[i].el}${i + 1}`;
const fmt = (v, d) => (v === null || v === undefined ? "" : v.toFixed(d));
const kindOf = (n) => ({ 2: "Distance", 3: "Angle", 4: "Dihedral" }[n]);
const unitOf = (n) => (n === 2 ? "Å" : "°");

let toastTimer;
function toast(msg, isError = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = isError ? "error" : "";
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), isError ? 6000 : 2500);
}

function download(filename, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ------------------------------------------------------------------ 3D view
function drawModel(fit) {
  const view = fit ? null : viewer.getView();
  viewer.removeAllModels();
  if (!state.atoms) { viewer.render(); return; }
  const nb = state.atoms.map(() => []);
  for (const [i, j] of state.bonds) { nb[i].push(j); nb[j].push(i); }
  const atoms = state.atoms.map((a, i) => ({
    elem: a.el, x: a.x, y: a.y, z: a.z, index: i, serial: i + 1,
    bonds: nb[i], bondOrder: nb[i].map(() => 1),
  }));
  const model = viewer.addModel();
  model.addAtoms(atoms);
  viewer.setStyle({}, {
    stick: { radius: 0.12, colorscheme: "Jmol" },
    sphere: { scale: 0.26, colorscheme: "Jmol" },
  });
  viewer.setClickable({}, true, (atom) => onAtomClick(atom.index));
  viewer.setHoverable({}, true,
    (atom) => {
      if ($("chk-labels").checked) return;
      if (hoverLabel) viewer.removeLabel(hoverLabel);
      hoverLabel = viewer.addLabel(label(atom.index), labelStyle(atom, "#111827", 0.85));
    },
    () => { if (hoverLabel) { viewer.removeLabel(hoverLabel); hoverLabel = null; } });
  if (view) viewer.setView(view); else viewer.zoomTo();
}

function labelStyle(p, color, bgOpacity) {
  return {
    position: { x: p.x, y: p.y, z: p.z }, fontSize: 12, fontColor: color, inFront: true,
    showBackground: true, backgroundColor: "white", backgroundOpacity: bgOpacity,
    borderThickness: 0, alignment: "center",
  };
}

function drawOverlays() {
  viewer.removeAllShapes();
  viewer.removeAllLabels();
  hoverLabel = null;
  if (!state.atoms) { viewer.render(); return; }
  if ($("chk-labels").checked) {
    state.atoms.forEach((a, i) => viewer.addLabel(label(i), labelStyle(a, "#374151", 0.6)));
  }
  for (const i of fragment) {
    const a = state.atoms[i];
    viewer.addSphere({ center: { x: a.x, y: a.y, z: a.z }, radius: 0.4, color: FRAG_COLOR,
                       opacity: 0.4, alpha: 0.4 });
  }
  drawCell();
  selection.forEach((i, k) => {
    const a = state.atoms[i];
    viewer.addSphere({ center: { x: a.x, y: a.y, z: a.z }, radius: 0.48, color: SEL_COLOR,
                       opacity: 0.45, alpha: 0.45 });
    if (!$("chk-labels").checked) {
      viewer.addLabel(`${k + 1}: ${label(i)}`,
        { ...labelStyle(a, "#92400e", 0.9), screenOffset: { x: 0, y: -18 } });
    }
    if (k > 0) {
      const b = state.atoms[selection[k - 1]];
      viewer.addCylinder({ start: { x: b.x, y: b.y, z: b.z }, end: { x: a.x, y: a.y, z: a.z },
                           radius: 0.035, color: SEL_COLOR, dashed: true, fromCap: 1, toCap: 1 });
    }
  });
  viewer.render();
}

function drawCell() {
  const c = state.cell;
  if (!c) return;
  const v = (f) => ({ x: f[0] * c[0][0] + f[1] * c[1][0] + f[2] * c[2][0],
                      y: f[0] * c[0][1] + f[1] * c[1][1] + f[2] * c[2][1],
                      z: f[0] * c[0][2] + f[1] * c[1][2] + f[2] * c[2][2] });
  const corners = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
  for (let p = 0; p < 8; p++) {
    for (let q = p + 1; q < 8; q++) {
      const diff = corners[p].reduce((n, x, k) => n + Math.abs(x - corners[q][k]), 0);
      if (diff === 1) {
        viewer.addCylinder({ start: v(corners[p]), end: v(corners[q]), radius: 0.025,
                             color: "#64748b", fromCap: 1, toCap: 1 });
      }
    }
  }
}

// ------------------------------------------------------------------ selection
function onAtomClick(i) {
  if (mouseMode !== "select") return;
  if (clickMods.ctrl) return selectPiece(i);
  if (clickMods.shift) {
    if (fragment.has(i)) fragment.delete(i); else fragment.add(i);
    return updateFragment();
  }
  toggleSelect(i);
}

function toggleSelect(i) {
  const at = selection.indexOf(i);
  if (at >= 0) selection.splice(at, 1);
  else {
    if (selection.length === 4) selection.shift();
    selection.push(i);
  }
  updateSelection();
}

function setSelection(list) {
  selection = list.slice(0, 4);
  updateSelection();
}

async function updateSelection() {
  drawOverlays();
  updateModeHint();
  renderSelectionPanel();
  renderTable();
  measurement = null;
  if (selection.length >= 2) {
    const wanted = selection.slice();
    try {
      const m = await api("/api/measure", { atoms: wanted });
      if (String(wanted) !== String(selection)) return; // selection changed meanwhile
      measurement = m;
    } catch (err) { toast(err.message, true); }
  }
  renderMeasure();
}

function renderSelectionPanel() {
  const chips = $("sel-atoms");
  chips.replaceChildren(...selection.map((i, k) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = `<b>${k + 1}</b>${label(i)}`;
    return c;
  }));
  $("sel-hint").hidden = selection.length >= 2;
  const one = selection.length === 1;
  $("pos-form").hidden = !one;
  if (one) {
    const a = state.atoms[selection[0]];
    $("pos-x").value = a.x.toFixed(6);
    $("pos-y").value = a.y.toFixed(6);
    $("pos-z").value = a.z.toFixed(6);
  }
}

function renderMeasure() {
  const box = $("measure");
  if (!measurement || selection.length < 2) { box.hidden = true; return; }
  const n = selection.length;
  box.hidden = false;
  $("measure-label").textContent = `${kindOf(n)} ${measurement.labels.join("–")}`;
  $("measure-value").textContent = `${measurement.value.toFixed(n === 2 ? 4 : 2)} ${unitOf(n)}`;
  $("set-unit").textContent = unitOf(n);
  if (document.activeElement !== $("set-value")) {
    $("set-value").value = measurement.value.toFixed(n === 2 ? 4 : 2);
  }
  renderMoveHint();
}

function renderMoveHint() {
  if (!measurement) return;
  const L = measurement.labels, n = L.length;
  $("move-hint").textContent = mode() === "atom" ? `Only ${L[n - 1]} moves.` : {
    2: `The smaller fragment moves along the ${L[0]}–${L[1]} line; the rest stays fixed.`,
    3: `The smaller end (${L[0]} or ${L[2]} side) rotates about ${L[1]}.`,
    4: `The smaller side of the ${L[1]}–${L[2]} bond rotates about it.`,
  }[n];
}
document.querySelectorAll("input[name=mode]").forEach((r) => (r.onchange = renderMoveHint));

// ------------------------------------------------------------------ panels
function render(fit) {
  const has = !!state.file;
  $("file-name").textContent = has ? `${state.file} — ${state.program}`
    : "No file open. Use Open… or drop an output or structure file here.";
  $("file-name").className = has ? "" : "muted";
  $("btn-undo").disabled = !state.canUndo;
  $("btn-redo").disabled = !state.canRedo;
  $("btn-revert").disabled = !state.modified;
  $("modified-badge").hidden = !state.modified;
  $("stale").hidden = !state.stale;
  for (const id of ["btn-delete", "btn-bond", "btn-center", "btn-add", "btn-change-el",
                    "btn-export", "btn-group", "btn-frag-sel", "btn-frag-side", "btn-frag-piece"]) {
    $(id).disabled = !has;
  }
  fillSelect($("group"), state.groups || [], ([k, lbl]) => [k, lbl]);
  fillSelect($("export-format"), [...(state.writers || []), ["trajectory", "All frames", ".xyz"]],
             ([k, lbl, ext]) => [k, `${lbl} (${ext || "coord"})`]);
  if (has && document.activeElement !== $("charge")) $("charge").value = state.job.charge ?? 0;
  if (has && document.activeElement !== $("mult")) $("mult").value = state.job.mult ?? 1;
  for (const w of state.warnings || []) toast(w);
  state.warnings = [];
  renderFrames();
  drawModel(fit);
  updateFragmentInfo();
  updateSelection();
}

function fillSelect(sel, items, fn) {
  if (sel.options.length || !items.length) return;  // static lists: fill once
  for (const item of items) {
    const [value, text] = fn(item);
    sel.add(new Option(text, value));
  }
}

function renderFrames() {
  const frames = state.frames || [];
  $("frame-count").textContent = frames.length ? `(${frames.length})` : "";
  $("frames").replaceChildren(...frames.map((f, i) => {
    const row = document.createElement("div");
    row.className = "item" + (i === state.frame ? " active" : "");
    row.innerHTML = `<span class="num">${i}</span><span></span><span class="val"></span>
                     <span class="sub"></span>`;
    row.children[1].textContent = f.label;
    row.children[2].textContent = f.rel === null ? "" : `${fmt(f.rel, 2)}`;
    row.children[3].textContent = f.energy === null ? `${f.natoms} atoms`
      : `${f.energy.toFixed(8)} Eh · ${f.natoms} atoms`;
    row.title = "ΔE in kcal/mol relative to the lowest frame";
    row.onclick = () => chooseFrame(i);
    return row;
  }));
  $("frames").querySelector(".active")?.scrollIntoView({ block: "nearest" });
  drawChart(frames);
}

function drawChart(frames) {
  const svg = $("energy-chart");
  const pts = frames.map((f, i) => [i, f.rel]).filter((p) => p[1] !== null);
  svg.hidden = pts.length < 2;
  if (svg.hidden) return;
  const W = svg.clientWidth || 240, H = 110, pad = 10;
  const maxX = Math.max(1, frames.length - 1);
  const maxY = Math.max(...pts.map((p) => p[1])) || 1;
  const x = (i) => pad + (i / maxX) * (W - 2 * pad);
  const y = (v) => pad + (1 - v / maxY) * (H - 2 * pad - 12);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const line = pts.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(" ");
  svg.innerHTML =
    `<polyline points="${line}" fill="none" stroke="#2563eb" stroke-width="1.6"/>` +
    pts.map((p) => `<circle class="pt" data-i="${p[0]}" cx="${x(p[0])}" cy="${y(p[1])}"
       r="${p[0] === state.frame ? 5 : 3}" fill="${p[0] === state.frame ? SEL_COLOR : "#2563eb"}">
       <title>Frame ${p[0]}: ${p[1].toFixed(2)} kcal/mol</title></circle>`).join("") +
    `<text x="${pad}" y="${H - 2}" font-size="10" fill="#6b7280">ΔE range ${maxY.toFixed(2)} kcal/mol</text>`;
  svg.querySelectorAll(".pt").forEach((c) => (c.onclick = () => chooseFrame(+c.dataset.i)));
}

function chooseFrame(i) {
  if (i === state.frame) return;
  if (state.modified && !confirm("Discard the edits made to this frame?")) return;
  run("/api/frame", { index: i }, { keepSelection: true });
}

function renderTable() {
  const box = $("table");
  if (!state.atoms) { box.replaceChildren(); return; }
  const q = $("table-filter").value.trim().toLowerCase();
  const matches = (ids) => !q || ids.some((i) => label(i).toLowerCase() === q
    || state.atoms[i].el.toLowerCase() === q || String(i + 1) === q);
  const sel = new Set(selection);
  let rows = [];
  if (currentTab === "bonds") {
    rows = state.bonds.filter(([i, j]) => matches([i, j])).map(([i, j, d]) =>
      [[i, j], `${label(i)} – ${label(j)}`, `${d.toFixed(4)} Å`]);
  } else if (currentTab === "angles") {
    rows = state.angles.filter(([i, j, k]) => matches([i, j, k])).map(([i, j, k, a]) =>
      [[i, j, k], `${label(i)} – ${label(j)} – ${label(k)}`, `${a.toFixed(2)}°`]);
  } else {
    rows = state.atoms.map((a, i) => [i, a]).filter(([i]) => matches([i])).map(([i, a]) =>
      [[i], label(i), a.x.toFixed(5), a.y.toFixed(5), a.z.toFixed(5)]);
  }
  const shown = rows.slice(0, 2000);
  box.replaceChildren(...shown.map(([ids, ...cells]) => {
    const row = document.createElement("div");
    row.className = "item" + (currentTab === "coords" ? " coord" : "")
      + (ids.every((i) => sel.has(i)) && sel.size === ids.length ? " hit" : "");
    for (const c of cells) {
      const s = document.createElement("span");
      s.textContent = c;
      row.appendChild(s);
    }
    row.onclick = () => setSelection(ids);
    return row;
  }));
  if (rows.length > shown.length) toast(`Showing the first ${shown.length} of ${rows.length} rows; use the filter.`);
}

// ------------------------------------------------------------------ actions
const mode = () => document.querySelector("input[name=mode]:checked").value;
const elem = () => {
  const v = $("elem").value.trim();
  return v.charAt(0).toUpperCase() + v.slice(1).toLowerCase();
};

$("set-form").onsubmit = (e) => {
  e.preventDefault();
  run("/api/edit", { op: "set", atoms: selection, value: parseFloat($("set-value").value), mode: mode() });
};
$("pos-form").onsubmit = (e) => {
  e.preventDefault();
  run("/api/edit", { op: "position", atoms: selection,
                     xyz: [$("pos-x").value, $("pos-y").value, $("pos-z").value].map(Number) });
};
$("btn-change-el").onclick = () => run("/api/edit", { op: "element", atoms: selection, symbol: elem() });
$("btn-add").onclick = async () => {
  const attach = selection.length ? selection[selection.length - 1] : null;
  if (await run("/api/edit", { op: "add", atoms: attach === null ? [] : [attach], symbol: elem() })) {
    setSelection([state.atoms.length - 1]);
  }
};
$("btn-delete").onclick = () => deleteSelected();
$("btn-bond").onclick = () => run("/api/edit", { op: "toggle_bond", atoms: selection });
$("btn-center").onclick = () => run("/api/edit", { op: "center" }, { fit: true });
$("btn-undo").onclick = () => run("/api/undo", {});
$("btn-redo").onclick = () => run("/api/redo", {});
$("btn-revert").onclick = () => {
  if (confirm("Discard all edits to this frame?")) run("/api/revert", {}, { keepSelection: false });
};
$("btn-clear").onclick = () => setSelection([]);
$("btn-reset-view").onclick = () => { viewer.zoomTo(); viewer.render(); };
$("chk-labels").onchange = () => drawOverlays();
$("table-filter").oninput = () => renderTable();
document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => {
  currentTab = t.dataset.tab;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  renderTable();
}));

function deleteSelected() {
  if (!selection.length) return toast("Select the atoms to delete first.", true);
  run("/api/edit", { op: "delete", atoms: selection }, { keepSelection: false });
}

async function exportAs(format) {
  if (!state.file) return;
  try {
    const r = await api("/api/export", { format, charge: $("charge").value, mult: $("mult").value });
    download(r.filename, r.text);
    toast(`Saved ${r.filename}`);
  } catch (err) { toast(err.message, true); }
}
$("btn-export").onclick = () => exportAs($("export-format").value);

// ------------------------------------------------------------------ fragments
function updateFragment() { drawOverlays(); updateFragmentInfo(); updateModeHint(); }

function updateFragmentInfo() {
  const n = fragment.size;
  $("frag-count").textContent = n ? `Fragment: ${n} atom${n > 1 ? "s" : ""}`
    : "No fragment yet: Shift+click atoms or use the buttons below";
}

function setFragment(list) { fragment = new Set(list); updateFragment(); }

async function selectPiece(i) {
  try { setFragment((await api("/api/fragment", { op: "piece", atom: i })).atoms); }
  catch (err) { toast(err.message, true); }
}

$("btn-frag-clear").onclick = () => setFragment([]);
$("btn-frag-sel").onclick = () => {
  if (!selection.length) return toast("Select atoms first.", true);
  setFragment(selection);
};
$("btn-frag-piece").onclick = () => {
  if (!selection.length) return toast("Select an atom of the piece first.", true);
  selectPiece(selection[selection.length - 1]);
};
$("btn-frag-side").onclick = async () => {
  if (selection.length < 2) return toast("Select a bond: atom A, then atom B. The fragment becomes B's side.", true);
  try { setFragment((await api("/api/fragment", { op: "side", atoms: selection.slice(-2) })).atoms); }
  catch (err) { toast(err.message, true); }
};
$("btn-group").onclick = async () => {
  if (!selection.length) return toast("Select a terminal atom (e.g. an H) to replace, or an atom to attach to.", true);
  const ok = await run("/api/edit", { op: "group", group: $("group").value, atoms: [selection[selection.length - 1]] });
  const added = ok ? state.result || [] : [];
  if (!added.length) return;
  const anchor = added[0];
  const bond = state.bonds.find(([i, j]) => (i === anchor && !added.includes(j)) || (j === anchor && !added.includes(i)));
  const parent = bond ? (bond[0] === anchor ? bond[1] : bond[0]) : null;
  fragment = new Set(added);
  setSelection(parent === null ? [anchor] : [parent, anchor]);
  updateFragment();
  toast("Group added and selected as the fragment. Rotate fragment + drag turns it about the new bond.");
};

// ------------------------------------------------------------------ mouse modes
const HINTS = {
  select: "Drag to rotate, scroll to zoom, right-drag to pan. Click atoms to select.",
  move: "Drag moves the cyan fragment in the screen plane. Right-drag pans, scroll zooms.",
};

function updateModeHint() {
  if (drag) return;
  let text = HINTS[mouseMode];
  if (mouseMode === "rotate") {
    text = selection.length === 2
      ? `Drag left/right turns the fragment about the ${label(selection[0])}–${label(selection[1])} bond.`
      : "Drag rotates the fragment about its centre; Shift+drag spins it in the screen plane.";
  }
  $("viewer-hint").textContent = text;
}

function setMouseMode(m) {
  mouseMode = m;
  document.querySelectorAll("#modes .mode").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
  $("viewer-wrap").classList.toggle("mode-move", m === "move");
  $("viewer-wrap").classList.toggle("mode-rotate", m === "rotate");
  updateModeHint();
  if (m !== "select" && !fragment.size && state.atoms) {
    toast("Choose a fragment first: Shift+click atoms, or use the Fragment panel.");
  }
}
document.querySelectorAll("#modes .mode").forEach((b) => (b.onclick = () => setMouseMode(b.dataset.mode)));

// ------------------------------------------------------------------ dragging fragments
const v3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  unit: (a) => { const n = Math.hypot(...a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; },
};
const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

function axisAngleMatrix(u, t) {
  const [x, y, z] = u, c = Math.cos(t), s = Math.sin(t), C = 1 - c;
  return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
          [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
          [z * x * C - y * s, z * y * C + x * s, c + z * z * C]];
}
const matMul = (A, B) => A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
const matVec = (A, v) => A.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);

// Map a screen displacement (pixels) to a model displacement in the plane facing the camera,
// using the local projection at point c. Built from 3Dmol's own projection, so it is correct
// for any camera orientation and zoom.
function screenMapper(c) {
  const P = (p) => viewer.modelToScreen({ x: p[0], y: p[1], z: p[2] });
  const s0 = P(c);
  const cols = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((e) => { const s = P(v3.add(c, e)); return [s.x - s0.x, s.y - s0.y]; });
  const Jx = cols.map((q) => q[0]), Jy = cols.map((q) => q[1]);
  const a = v3.dot(Jx, Jx), b = v3.dot(Jx, Jy), d = v3.dot(Jy, Jy), det = a * d - b * b;
  if (Math.abs(det) < 1e-12) return null;
  const toModel = (dx, dy) => {
    const p = (d * dx - b * dy) / det, q = (-b * dx + a * dy) / det;
    return v3.add(v3.scale(Jx, p), v3.scale(Jy, q));
  };
  const right = v3.unit(toModel(1, 0)), up = v3.unit(toModel(0, -1));
  return { toModel, right, up, toward: v3.cross(right, up) };
}

let drag = null;
let redrawPending = false;

function scheduleRedraw() {
  if (redrawPending) return;
  redrawPending = true;
  requestAnimationFrame(() => { redrawPending = false; drawModel(false); drawOverlays(); });
}

function startDrag(e) {
  const idx = [...fragment];
  const orig = idx.map((i) => [state.atoms[i].x, state.atoms[i].y, state.atoms[i].z]);
  const centre = v3.scale(orig.reduce(v3.add, [0, 0, 0]), 1 / orig.length);
  const map = screenMapper(centre);
  if (!map) return toast("Cannot map the mouse to 3D at this view; rotate the view slightly.", true);
  let axis = null, pivot = centre;
  if (mouseMode === "rotate" && selection.length === 2) {
    const [a, b] = selection.map((i) => [state.atoms[i].x, state.atoms[i].y, state.atoms[i].z]);
    axis = v3.unit(v3.sub(b, a));
    pivot = a;
  }
  drag = { idx, orig, map, axis, pivot, x0: e.clientX, y0: e.clientY, lastX: e.clientX, lastY: e.clientY,
           R: IDENTITY, turned: 0, moved: false };
  $("viewer-wrap").classList.add("dragging");
}

function moveDrag(e) {
  const dx = e.clientX - drag.x0, dy = e.clientY - drag.y0;
  const ddx = e.clientX - drag.lastX, ddy = e.clientY - drag.lastY;
  drag.lastX = e.clientX;
  drag.lastY = e.clientY;
  if (Math.hypot(dx, dy) > 2) drag.moved = true;
  let positions;
  if (mouseMode === "move") {
    const delta = drag.map.toModel(dx, dy);
    positions = drag.orig.map((p) => v3.add(p, delta));
    $("viewer-hint").textContent = `Moved ${Math.hypot(...delta).toFixed(2)} Å`;
  } else {
    let axis, ang;
    if (drag.axis) {
      axis = drag.axis;
      ang = ddx * 0.01;
      drag.turned += ang;
      $("viewer-hint").textContent = `Turned ${(drag.turned * 180 / Math.PI).toFixed(1)}° about the bond`;
    } else if (e.shiftKey) {
      axis = drag.map.toward;
      ang = -ddx * 0.01;
    } else {
      const len = Math.hypot(ddx, ddy);
      if (!len) return;
      axis = v3.unit(v3.add(v3.scale(drag.map.up, ddx), v3.scale(drag.map.right, ddy)));
      ang = len * 0.01;
    }
    drag.R = matMul(axisAngleMatrix(axis, ang), drag.R);
    positions = drag.orig.map((p) => v3.add(drag.pivot, matVec(drag.R, v3.sub(p, drag.pivot))));
  }
  positions.forEach((p, k) => Object.assign(state.atoms[drag.idx[k]], { x: p[0], y: p[1], z: p[2] }));
  scheduleRedraw();
}

async function endDrag() {
  const d = drag;
  drag = null;
  $("viewer-wrap").classList.remove("dragging");
  if (!d.moved) { restore(d); updateModeHint(); return; }
  const coords = d.idx.map((i) => [state.atoms[i].x, state.atoms[i].y, state.atoms[i].z]);
  const ok = await run("/api/edit", { op: "positions", atoms: d.idx, coords });
  if (!ok) await run("/api/state");  // resynchronise with the server copy
  updateModeHint();
}

function restore(d) {
  d.orig.forEach((p, k) => Object.assign(state.atoms[d.idx[k]], { x: p[0], y: p[1], z: p[2] }));
  scheduleRedraw();
}

function cancelDrag() {
  const d = drag;
  drag = null;
  $("viewer-wrap").classList.remove("dragging");
  restore(d);
  updateModeHint();
}

// Capture-phase listeners run before 3Dmol's own handlers, so in Move/Rotate mode the left
// button edits the fragment instead of turning the camera (right-drag and wheel still work).
$("viewer-wrap").addEventListener("mousedown", (e) => {
  clickMods = { shift: e.shiftKey, ctrl: e.ctrlKey || e.metaKey };
  if (mouseMode === "select" || e.button !== 0 || !state.atoms || e.target.closest("#modes")) return;
  e.stopPropagation();
  e.preventDefault();
  if (!fragment.size) return toast("Choose a fragment first: Shift+click atoms, or use the Fragment panel.", true);
  startDrag(e);
}, true);
window.addEventListener("mousemove", (e) => {
  if (!drag) return;
  e.stopPropagation();
  e.preventDefault();
  moveDrag(e);
}, true);
window.addEventListener("mouseup", (e) => {
  if (!drag) return;
  e.stopPropagation();
  e.preventDefault();
  endDrag();
}, true);

// ------------------------------------------------------------------ opening files
async function openFile(file) {
  if (!file) return;
  if (state.modified && !confirm("Discard the current edits and open another file?")) return;
  toast(`Reading ${file.name}…`);
  const text = await file.text();
  if (await run("/api/open", { name: file.name, text }, { keepSelection: false, fit: true })) {
    toast(`Opened ${file.name}: ${state.frames.length} frame(s), ${state.atoms.length} atoms`);
  }
}
$("btn-open").onclick = () => $("file-input").click();
$("file-input").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };

let dragDepth = 0;
window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; $("drop").hidden = false; });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drop").hidden = true; } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  $("drop").hidden = true;
  openFile(e.dataTransfer.files[0]);
});

// ------------------------------------------------------------------ keyboard
window.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (e.key === "Escape") {
    if (drag) cancelDrag(); else setSelection([]);
    return;
  }
  if (typing) return;
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === "z" && !e.shiftKey) { e.preventDefault(); run("/api/undo", {}); }
  else if ((e.ctrlKey || e.metaKey) && (k === "y" || (k === "z" && e.shiftKey))) { e.preventDefault(); run("/api/redo", {}); }
  else if ((e.ctrlKey || e.metaKey) && k === "o") { e.preventDefault(); $("file-input").click(); }
  else if (e.key === "Delete") deleteSelected();
  else if (!e.ctrlKey && !e.metaKey && !e.altKey && { s: 1, m: 1, r: 1 }[k]) {
    setMouseMode({ s: "select", m: "move", r: "rotate" }[k]);
  }
});
window.addEventListener("resize", () => { viewer.resize(); drawChart(state.frames || []); });

run("/api/state", undefined, { fit: true });
