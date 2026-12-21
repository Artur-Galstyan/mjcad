import loadMujoco from "@mujoco/mujoco";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { API, fetchRetry, pill } from "./api.js";
import { axisGap, featureDims, flat, pickFeature, planeGap, pointLine, pointPlane, rectOf, spread } from "./measure.js";

const MESH = 7, SLIDE = 2, HINGE = 3;

/**
 * @typedef {import("@mujoco/mujoco").MjModel} MjModel
 * @typedef {import("@mujoco/mujoco").MjData} MjData
 * @typedef {{ type: "face" | "edge" | "vertex" | "body", index: number, label?: string }} Pick
 * @typedef {{ center: number[], axis: number[], r: number }} Circle
 * @typedef {{ faces: { body: number, vertices: number[], triangles: number[], circle?: Circle, plane?: { point: number[], normal: number[] }, loops?: { circle?: Circle, pts?: number[] }[] }[], edges: { body: number, points: number[], circle?: Circle, length?: number }[], verts: { body: number, point: number[] }[] }} Topo
 * @typedef {{ pt: THREE.Vector3, box: THREE.Box3, circ?: { c: THREE.Vector3, a: THREE.Vector3, r: number }, pln?: { p: THREE.Vector3, n: THREE.Vector3 }, lin?: { p: THREE.Vector3, d: THREE.Vector3 }, vtx?: THREE.Vector3, len?: number, obb?: { box: THREE.Box3, M: THREE.Matrix4 } }} Item
 * @typedef {{ dof: number, adr: number, hinge: boolean, a: THREE.Vector3, ax: THREE.Vector3, e1: THREE.Vector3, e2: THREE.Vector3, drive: [number, number][], from: number, prev: number, q0: number, acc: number, target: number }} Pin
 */

const mj = await loadMujoco();
/** @type {MjModel | undefined} */ let model;
/** @type {MjData | undefined} */ let data;
/** @type {Topo} */ let topo = { faces: [], edges: [], verts: [] };
let version = 0;
/** @type {(THREE.Mesh | null)[]} */ let objects = [];
/** @type {THREE.Mesh[]} */ let faceMeshes = [];
/** @type {THREE.LineSegments[]} */ let edgeLines = [];
/** @type {THREE.LineSegments[]} */ let edgeHi = [];
/** @type {THREE.Points[]} */ let vertHi = [];
let dirty = true, until = 0;
/** @type {Pick[]} */ let selection = [];
/** @type {Pin | null} */ let pin = null;
/** @type {Map<number, string>} */ let labelOf = new Map();
/** @type {{ label: string, index: number }[]} */ let list = [];
/** @type {Set<string>} */ const hidden = new Set();
let showBodies = true;
let playing = false;
/** @type {number[]} */ let speeds = [];
let actKey = "";
const playTip = /** @type {HTMLElement} */ (document.getElementById("play-tip"));
const playBtn = /** @type {HTMLButtonElement} */ (document.getElementById("play"));
const resetBtn = /** @type {HTMLButtonElement} */ (document.getElementById("reset"));
playTip.classList.remove("hidden");
let lastView = "";

const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById("view"));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf0f0f0);
scene.add(new THREE.HemisphereLight(0xffffff, 0x888888, 0.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(1, -1, 3);
scene.add(sun);

const PALETTE = [0x5b8db8, 0x9a9378, 0x7fa37f, 0x9a7fb0, 0xd6c19a, 0x4f9e9b, 0xc26a61, 0x8c9b5a, 0xc78fa0, 0x7a86b8];
const matOpts = { side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 };
const material = new THREE.MeshStandardMaterial({ color: PALETTE[0], roughness: 0.6, metalness: 0, ...matOpts });
/** @type {Map<number, THREE.MeshStandardMaterial>} */ let bodyMat = new Map();

// overlay groups are indexed by MuJoCo body id and follow the body pose, not the recentred geom.
const overlay = new THREE.Group();
scene.add(overlay);
/** @type {THREE.Group[]} */ let bodies = [];
const DARK = 0x222222, ORANGE = 0xff8800;
const edgeMat = new THREE.LineBasicMaterial({ color: 0x333333, transparent: true, opacity: 0.6, toneMapped: false });
const edgeSel = new THREE.LineBasicMaterial({ color: ORANGE, toneMapped: false });
const vertSel = new THREE.PointsMaterial({ color: ORANGE, size: 8, sizeAttenuation: false, toneMapped: false, depthTest: false });
const faceOpts = { toneMapped: false, side: THREE.DoubleSide, depthWrite: false, transparent: true,
  polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 };
const faceMat = new THREE.MeshBasicMaterial({ ...faceOpts, opacity: 0, visible: false });
const faceSel = new THREE.MeshBasicMaterial({ ...faceOpts, color: ORANGE, opacity: 0.4 });
const ghostMat = Object.assign(material.clone(), { transparent: true, opacity: 0.08, depthWrite: false });
const edgeGhost = new THREE.LineBasicMaterial({ color: DARK, transparent: true, opacity: 0.05, depthWrite: false });
/** @param {number} body */
const ghost = (body) => hidden.has(labelOf.get(body) ?? "");
/** @template {{ body: number }} T @param {THREE.Object3D[]} objs @param {T[]} t */
const live = (objs, t) => objs.filter((_, i) => !ghost(t[i].body));
function refreshSelection() {
  locked = false;
  hover = null;
  lastHover = "";
  fetch(API + "selection", { method: "POST", body: JSON.stringify(selection) }).catch(() => {});
  const view = JSON.stringify([...hidden]);
  if (view !== lastView) fetch(API + "view", { method: "POST", body: (lastView = view) }).catch(() => {});
  const whole = new Set(selection.map((s) => s.label));
  faceMeshes.forEach((m, i) => (m.material = whole.has(labelOf.get(topo.faces[i].body)) ? faceSel : faceMat));
  edgeLines.forEach((l) => (l.material = ghost(l.userData.body) ? edgeGhost : edgeMat));
  edgeHi.forEach((l) => (l.removeFromParent(), l.geometry.dispose()));
  /** @type {Map<number, number[]>} */
  const hi = new Map();
  for (const s of selection) if (s.type === "edge") {
    const e = topo.edges[s.index];
    let p = hi.get(e.body);
    if (!p) hi.set(e.body, (p = []));
    seg(e.points, p);
  }
  edgeHi = [...hi].map(([body, pos]) => {
    const l = lines(pos, edgeSel);
    l.renderOrder = 1;
    bodies[body].add(l);
    return l;
  });
  vertHi.forEach((p) => (p.removeFromParent(), p.geometry.dispose()));
  /** @type {Map<number, number[]>} */
  const vp = new Map();
  for (const s of selection) if (s.type === "vertex") {
    const v = topo.verts[s.index];
    vp.set(v.body, [...(vp.get(v.body) ?? []), ...v.point]);
  }
  vertHi = [...vp].map(([body, pos]) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    const p = new THREE.Points(g, vertSel);
    p.renderOrder = 2;
    bodies[body].add(p);
    return p;
  });
  objects.forEach((o, b) => o && (o.material = ghost(b) ? ghostMat : bodyMat.get(b) ?? material));
  for (const s of selection) {
    if (s.type === "face") faceMeshes[s.index].material = faceSel;
  }
  renderBodies(true);
  syncCaps();
  applyExplode();
}
/** @param {number[]} p @param {number[]} out */
function seg(p, out) {
  for (let i = 3; i < p.length; i += 3) out.push(p[i - 3], p[i - 2], p[i - 1], p[i], p[i + 1], p[i + 2]);
}
/** @param {number[]} pos @param {THREE.Material} m */
function lines(pos, m) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  return new THREE.LineSegments(g, m);
}

const bodiesCard = /** @type {HTMLElement} */ (document.getElementById("bodies"));
const bodiesBtn = /** @type {HTMLButtonElement} */ (document.getElementById("bodies-toggle"));
const ICONS = {
  eye: '<path d="M2.06 12.35a1 1 0 0 1 0-.7 10.75 10.75 0 0 1 19.88 0 1 1 0 0 1 0 .7 10.75 10.75 0 0 1-19.88 0"/><circle cx="12" cy="12" r="3"/>',
  off: '<path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68"/><path d="M6.61 6.61A13.53 13.53 0 0 0 2 12s3 7 10 7a9.74 9.74 0 0 0 5.39-1.61"/><path d="M14.12 14.12a3 3 0 1 1-4.24-4.24"/><line x1="2" x2="22" y1="2" y2="22"/>',
  x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  focus: '<circle cx="12" cy="12" r="3"/><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>',
};
/** @param {string} icon @param {string} label @param {boolean} on @param {() => void} fn */
function iconBtn(icon, label, on, fn) {
  const b = document.createElement("button");
  b.className = "btn btn-ghost btn-xs btn-square" + (on ? " btn-active" : "");
  b.ariaLabel = label;
  b.title = label;
  b.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="size-4">${icon}</svg>`;
  b.onclick = (e) => (e.stopPropagation(), fn());
  return b;
}
/** @type {Set<string>} */ const collapsed = new Set();
/** @type {({ group: string } | { label: string })[]} */ let visible = [];
/** @type {HTMLElement[]} */ let rowEls = [];
let cursor = 0, pendingZ = false;
const groupOf = (/** @type {string} */ l) => l.slice(0, Math.max(0, l.lastIndexOf("/")));
const leaf = (/** @type {string} */ l) => l.slice(l.lastIndexOf("/") + 1);
const members = (/** @type {string} */ g) => list.filter((b) => groupOf(b.label) === g).map((b) => b.label);
const isOnly = (/** @type {string[]} */ ls) => ls.every((l) => !hidden.has(l)) && hidden.size === list.length - ls.length;
/** @param {string[]} ls */
function toggleHide(ls) {
  const off = ls.every((l) => hidden.has(l));
  ls.forEach((l) => (off ? hidden.delete(l) : hidden.add(l)));
  refreshSelection();
}
/** @param {string[]} ls */
function isolate(ls) {
  const only = isOnly(ls);
  hidden.clear();
  if (!only) list.forEach((b) => !ls.includes(b.label) && hidden.add(b.label));
  refreshSelection();
}
/** @param {string} label @param {boolean} multi */
function selectBody(label, multi) {
  const hit = { type: /** @type {const} */ ("body"), index: list.find((b) => b.label === label)?.index ?? 0, label };
  selection = multi ? (selection.some((s) => s.label === label) ? selection.filter((s) => s.label !== label) : [...selection, hit]) : [hit];
  refreshSelection();
}
/** @param {Pick} s */
const ownerBody = (s) => s.type === "face" ? topo.faces[s.index].body : s.type === "edge" ? topo.edges[s.index].body : s.type === "vertex" ? topo.verts[s.index].body : -1;
addEventListener("mjcad:report", (e) => {
  const d = /** @type {CustomEvent} */ (e).detail;
  d.labels = list.map((b) => b.label);
  d.picked = selection.filter((s) => s.type === "body").map((s) => s.label);
});
const selLabels = () => [...new Set(selection.flatMap((s) => labelOf.get(ownerBody(s)) ?? s.label ?? []))];
function markCursor() {
  rowEls.forEach((r, i) => r.classList.toggle("ring-1", i === cursor && document.activeElement === bodiesCard));
}
/** @param {boolean} [scroll] */
function renderBodies(scroll) {
  bodiesBtn.disabled = list.length < 2;
  const shown = list.length > 1 && showBodies;
  bodiesCard.classList.toggle("hidden", !shown);
  bodiesBtn.classList.toggle("btn-active", shown);
  const head = document.createElement("div");
  head.className = "flex items-center justify-between mb-1 h-6";
  head.innerHTML = '<span class="text-xs font-semibold opacity-60 flex-1">Bodies</span>';
  const all = document.createElement("button");
  all.className = "btn btn-ghost btn-xs" + (hidden.size ? "" : " invisible");
  all.textContent = "Show all";
  all.onclick = () => (hidden.clear(), refreshSelection());
  head.append(all, iconBtn(ICONS.x, "Hide panel", false, () => bodiesBtn.click()));
  /** @type {Map<string, string[]>} */
  const groups = new Map();
  /** @type {({ group: string } | { label: string })[]} */
  const top = [];
  for (const { label } of list) {
    const g = groupOf(label);
    if (!g) top.push({ label });
    else if (groups.has(g)) groups.get(g)?.push(label);
    else (groups.set(g, [label]), top.push({ group: g }));
  }
  visible = top.flatMap((en) => "group" in en ? [en, ...(collapsed.has(en.group) ? [] : (groups.get(en.group) ?? []).map((label) => ({ label })))] : [en]);
  cursor = Math.max(0, Math.min(cursor, visible.length - 1));
  const sel = new Set(selLabels());
  rowEls = visible.map((en, i) => {
    const ls = "group" in en ? groups.get(en.group) ?? [] : [en.label];
    const off = ls.every((l) => hidden.has(l)), picked = ls.some((l) => sel.has(l));
    const r = document.createElement("div");
    r.className = "flex items-center gap-1 h-8 rounded cursor-pointer ring-primary " + ("group" in en ? "pl-2 font-semibold" : groupOf(en.label) ? "pl-6" : "pl-2")
      + (picked && "label" in en ? " bg-warning/60" : " hover:bg-base-200") + (off ? " opacity-50" : "");
    const t = document.createElement("span");
    t.className = "truncate flex-1";
    t.textContent = "group" in en ? `${collapsed.has(en.group) ? "▸" : "▾"} ${en.group} (${ls.length})` : leaf(en.label);
    r.append(t,
      iconBtn(off ? ICONS.off : ICONS.eye, off ? "Show" : "Hide", false, () => toggleHide(ls)),
      iconBtn(ICONS.focus, isOnly(ls) ? "Show all" : "Isolate", isOnly(ls), () => isolate(ls)));
    r.onclick = (e) => {
      cursor = i;
      if ("group" in en) (collapsed.has(en.group) ? collapsed.delete(en.group) : collapsed.add(en.group), renderBodies());
      else selectBody(en.label, e.shiftKey || e.metaKey);
    };
    return r;
  });
  bodiesCard.replaceChildren(head, ...rowEls);
  markCursor();
  if (scroll) (document.activeElement === bodiesCard ? rowEls[cursor] : rowEls.find((_, i) => { const en = visible[i]; return "label" in en && sel.has(en.label); }))?.scrollIntoView({ block: "nearest" });
}
bodiesCard.tabIndex = 0;
bodiesCard.classList.add("outline-none");
bodiesCard.addEventListener("focus", markCursor);
bodiesCard.addEventListener("blur", markCursor);
const vimOff = () => localStorage.getItem("mjcad.vim") === "0";
bodiesCard.addEventListener("keydown", (e) => {
  if (vimOff() || e.ctrlKey || e.metaKey || e.altKey) return;
  const en = visible[cursor];
  const group = en && "group" in en ? en.group : null;
  const ls = !en ? [] : group !== null ? members(group) : [/** @type {{ label: string }} */ (en).label];
  const z = pendingZ;
  pendingZ = false;
  const toggleGroup = () => group !== null && (collapsed.has(group) ? collapsed.delete(group) : collapsed.add(group), renderBodies(true));
  if (e.key === "j" || e.key === "k") (cursor += e.key === "j" ? 1 : -1, renderBodies(true));
  else if (e.key === "Enter" && group === null && en) selectBody(ls[0], e.shiftKey);
  else if (e.key === "x") toggleHide(ls);
  else if (e.key === "o") isolate(ls);
  else if (e.key === "z") pendingZ = true;
  else if (e.key === " " || (e.key === "a" && z)) toggleGroup();
  else if (e.key === "Escape") bodiesCard.blur();
  else if (e.key === "B") (bodiesBtn.click(), bodiesCard.blur());
  else if (e.key === "m") (motorsHidden = !motorsHidden, showMotors());
  else return;
  e.preventDefault();
});
bodiesBtn.onclick = () => ((showBodies = !showBodies), renderBodies());
addEventListener("mjcad:project", () => hidden.clear());

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, stencil: true });
renderer.localClippingEnabled = true;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.5;
renderer.setPixelRatio(devicePixelRatio);
const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 100);
camera.up.set(0, 0, 1);
camera.position.set(0.3, -0.3, 0.21);
const controls = new OrbitControls(camera, canvas);

/** @type {{ axis: number, sign: number, off: number } | null} */ let section = null;
let modelBox = new THREE.Box3();
const plane = new THREE.Plane();
const caps = new THREE.Group();
scene.add(caps);
const secBtn = /** @type {HTMLButtonElement} */ (document.getElementById("section-toggle"));
const secCard = /** @type {HTMLElement} */ (document.getElementById("section-card"));
const secRange = /** @type {HTMLInputElement} */ (document.getElementById("section-range"));
const secAxes = /** @type {HTMLButtonElement[]} */ ([...secCard.querySelectorAll("[data-axis]")]);
const stencil = (/** @type {THREE.StencilOp} */ op, /** @type {THREE.Side} */ side) => new THREE.MeshBasicMaterial({
  side, colorWrite: false, depthWrite: false, depthTest: false, clippingPlanes: [plane], stencilWrite: true,
  stencilFunc: THREE.AlwaysStencilFunc, stencilFail: op, stencilZFail: op, stencilZPass: op,
});
const stBack = stencil(THREE.IncrementWrapStencilOp, THREE.BackSide);
const stFront = stencil(THREE.DecrementWrapStencilOp, THREE.FrontSide);
const capGeo = new THREE.PlaneGeometry(1, 1);
const kept = (/** @type {THREE.Vector3} */ p) => !section || plane.distanceToPoint(p) >= 0;
const pick = (/** @type {THREE.Intersection[]} */ hits) => hits.find((h) => kept(h.point));
function syncCaps() {
  caps.children.forEach((c) => (c.visible = !ghost(c.userData.body)));
  objects.forEach((o) => o?.children.forEach((s) => (s.visible = !ghost(s.userData.body))));
}
function buildCaps() {
  caps.children.forEach((c) => /** @type {THREE.Material} */ (/** @type {THREE.Mesh} */ (c).material).dispose());
  caps.clear();
  objects.forEach((o) => o?.clear());
  if (!section) return;
  /** @type {Map<number, number>} */
  const order = new Map();
  objects.forEach((o, b) => {
    if (!o) return;
    if (!order.has(b)) {
      order.set(b, order.size);
      const op = THREE.ReplaceStencilOp;
      const cap = new THREE.Mesh(capGeo, new THREE.MeshStandardMaterial({
        color: (bodyMat.get(b) ?? material).color.clone().multiplyScalar(0.75), roughness: 0.9, side: THREE.DoubleSide,
        stencilWrite: true, stencilRef: 0, stencilFunc: THREE.NotEqualStencilFunc, stencilFail: op, stencilZFail: op, stencilZPass: op,
      }));
      cap.renderOrder = order.size + 0.1;
      cap.frustumCulled = false;
      cap.userData.body = b;
      cap.onAfterRender = (r) => r.clearStencil();
      caps.add(cap);
    }
    for (const m of [stBack, stFront]) {
      const s = new THREE.Mesh(o.geometry, m);
      s.matrixAutoUpdate = false;
      s.renderOrder = /** @type {number} */ (order.get(b)) + 1;
      s.userData.body = b;
      o.add(s);
    }
  });
  syncCaps();
}
function movePlane() {
  if (!section) return;
  const { axis, sign, off } = section;
  plane.normal.set(0, 0, 0).setComponent(axis, sign);
  plane.constant = -sign * off;
  caps.position.copy(modelBox.getCenter(new THREE.Vector3())).setComponent(axis, off);
  caps.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), plane.normal);
  caps.scale.setScalar(modelBox.getSize(new THREE.Vector3()).length() * 1.5);
  dirty = true;
}
function applySection() {
  secBtn.classList.toggle("btn-active", !!section);
  secCard.classList.toggle("hidden", !section);
  const c = section ? [plane] : null;
  for (const m of [material, ghostMat, edgeMat, edgeSel, vertSel, edgeGhost, faceMat, faceSel, ...bodyMat.values()]) m.clippingPlanes = c;
  buildCaps();
  if (section) {
    const lo = modelBox.min.getComponent(section.axis), hi = modelBox.max.getComponent(section.axis);
    section.off = Math.min(hi, Math.max(lo, section.off));
    secRange.value = String(((section.off - lo) / (hi - lo || 1)) * 1000);
    secAxes.forEach((b) => b.classList.toggle("btn-active", Number(b.dataset.axis) === section?.axis));
  }
  movePlane();
  dirty = true;
}
/** @param {number} [axis] */
function cut(axis) {
  const d = controls.target.clone().sub(camera.position);
  axis ??= Math.abs(d.x) > Math.abs(d.y) ? 0 : 1;
  section = { axis, sign: Math.sign(d.getComponent(axis)) || 1, off: modelBox.getCenter(new THREE.Vector3()).getComponent(axis) };
  applySection();
}
secBtn.onclick = () => (section ? ((section = null), applySection()) : cut(), secBtn.blur());
secAxes.forEach((b) => (b.onclick = () => cut(Number(b.dataset.axis))));
document.getElementById("section-flip")?.addEventListener("click", () => section && ((section.sign *= -1), movePlane()));
secRange.oninput = () => {
  if (!section) return;
  const lo = modelBox.min.getComponent(section.axis), hi = modelBox.max.getComponent(section.axis);
  section.off = lo + (Number(secRange.value) / 1000) * (hi - lo);
  movePlane();
};
addEventListener("mjcad:project", () => ((section = null), applySection()));

const motorCard = document.createElement("div");
motorCard.className = "hidden self-start flex flex-col gap-1 rounded-2xl bg-base-100/70 backdrop-blur-md shadow-xl p-2 text-xs";
secCard.after(motorCard);
let motorsHidden = false;
const showMotors = () => motorCard.classList.toggle("hidden", !model?.nu || !playing || motorsHidden);
/** @param {MjModel} m */
function buildMotors(m) {
  const def = Array.from({ length: m.nu }, (_, i) => m.actuator_user[i * m.nuser_actuator]);
  const names = def.map((_, i) => nameAt(m.name_actuatoradr[i]) || "motor " + (i + 1));
  const key = [...names, ...def].join();
  if (key !== actKey) (actKey = key, (speeds = def));
  showMotors();
  motorCard.replaceChildren(...def.map((d, i) => {
    const max = Math.abs(d) * 3 || 10;
    const row = document.createElement("label");
    row.className = "flex items-center gap-2";
    const name = document.createElement("span");
    name.className = "w-20 truncate";
    name.title = names[i];
    name.textContent = names[i].replace(/^.*[/:]/, "").replace(/^hw_/, "").replace(/_(shaft|rotor)$/, "");
    const slide = model?.jnt_type[m.actuator_trnid[i * 2]] === SLIDE;
    const unit = slide ? "mm/s" : "rad/s";
    const val = document.createElement("span");
    val.className = "w-20 text-right tabular-nums";
    const r = document.createElement("input");
    r.type = "range";
    r.className = "range range-xs range-primary w-32";
    r.min = String(-max);
    r.max = String(max);
    r.step = String(max / 100);
    r.value = String(speeds[i]);
    const show = () => (val.textContent = `${Math.round(speeds[i] * (slide ? 1000 : 1) * 100) / 100} ${unit}`);
    r.oninput = () => {
      speeds[i] = Number(r.value);
      if (playing && data) data.ctrl[i] = speeds[i];
      show();
      dirty = true;
    };
    show();
    row.append(name, r, val);
    return row;
  }));
}

const expBtn = /** @type {HTMLButtonElement} */ (document.getElementById("explode-toggle"));
const expCard = /** @type {HTMLElement} */ (document.getElementById("explode-card"));
const expRange = /** @type {HTMLInputElement} */ (document.getElementById("explode-range"));
/** @type {THREE.Vector3[]} */ let centres = [];
/** @type {THREE.Vector3[]} */ let offs = [];
function applyExplode() {
  const k = Number(expRange.value) / 100;
  offs = [];
  if (k) {
    const ids = [...labelOf].filter(([b]) => centres[b]).map(([b]) => b);
    const mid = new THREE.Box3().setFromPoints(ids.map((b) => centres[b])).getCenter(new THREE.Vector3());
    const size = modelBox.getSize(new THREE.Vector3());
    const t = /** @type {const} */ (["x", "y", "z"]).map((a) => spread(ids.map((b) => centres[b][a]), mid[a], Math.max(size.x, size.y, size.z)));
    ids.forEach((b, i) => (offs[b] = new THREE.Vector3(t[0][i], t[1][i], t[2][i]).sub(mid).multiplyScalar(k * 1.5)));
  }
  update();
  drawDims();
  dirty = true;
}
/** @param {boolean} on */
function setExplode(on) {
  expCard.classList.toggle("hidden", !on);
  expBtn.classList.toggle("btn-active", on);
  if (!on) expRange.value = "0";
  applyExplode();
}
expBtn.onclick = () => (setExplode(expCard.classList.contains("hidden")), expBtn.blur());
expRange.oninput = applyExplode;
addEventListener("mjcad:project", () => setExplode(false));
const jntBtn = /** @type {HTMLButtonElement} */ (document.getElementById("joints-toggle"));
jntBtn.onclick = () => ((showJoints = !showJoints), jntBtn.classList.toggle("btn-active", showJoints), drawDims(), (dirty = true), jntBtn.blur());

const NS = "http://www.w3.org/2000/svg", BLUE = "#0a6cff", ORANGE_CSS = "#f80", V2 = THREE.Vector2;
const svg = document.createElementNS(NS, "svg");
svg.style.cssText = "position:fixed;left:0;top:0;width:100%;height:100%;pointer-events:none";
canvas.after(svg);
const font = "500 12px system-ui, sans-serif", ruler = /** @type {CanvasRenderingContext2D} */ (document.createElement("canvas").getContext("2d"));
ruler.font = font;
/** @typedef {({ k: "dim", a: THREE.Vector3, b: THREE.Vector3, text: string, n?: THREE.Vector3, what?: string } | { k: "dash", a: THREE.Vector3, b: THREE.Vector3 } | { k: "tag", p: THREE.Vector3, text: string, what?: string } | { k: "dia", c: THREE.Vector3, a: THREE.Vector3, r: number, text: string, what?: string } | { k: "loop", pts: THREE.Vector3[] })} Dim */
/** @type {Dim[]} */ let ds = [];
/** A click on a hovered feature keeps its dimensions while the pointer moves away. */
let locked = false;
/** @type {{ k: "hinge" | "slide" | "ball", a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, ax: THREE.Vector3, r: number, text: string, info: string }[]} */ let js = [];
let showJoints = false;
/** @typedef {import("./measure.js").P2} P2 */
/** @typedef {{ p: THREE.Vector3, n: THREE.Vector3, R: [P2, P2], hs: import("./measure.js").Hole[], rs: import("./measure.js").Rect[], uv: (q: THREE.Vector3) => P2, at: (a: number, b: number) => THREE.Vector3 }} Frame */
/** @type {Dim[]} */ let base = [];
/** @type {Frame | null} */ let fr = null;
/** @type {Frame | null} */ let hfr = null;
/** @type {Map<number, Frame | null>} */ const frames = new Map();
/** @type {string | null} */ let hover = null;
let ctr = new THREE.Vector3();
const UNITS = /** @type {Record<string, [number, number]>} */ ({ mm: [1000, 1], cm: [100, 2], m: [1, 3] });
/** @param {number} v */
function fmt(v) {
  const u = localStorage.getItem("mjcad.units") ?? "mm", [s, d] = UNITS[u] ?? UNITS.mm;
  return +(v * s).toFixed(d) + " " + u;
}
const vec = (/** @type {number[]} */ a, i = 0) => new THREE.Vector3().fromArray(a, i);
const perp = (/** @type {THREE.Vector3} */ a) => a.clone().cross(Math.abs(a.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0)).normalize();
/** Dimension from a to b; n (unit) moves the line 20px off the part along n's projection and adds extension lines.
 * @param {THREE.Vector3} a @param {THREE.Vector3} b @param {string} text @param {THREE.Vector3 | undefined} n @param {string} what */
const dim = (a, b, text, n, what) => ds.push({ k: "dim", a, b, text, n, what });
/** @param {THREE.Vector3} a @param {THREE.Vector3} b */
const dash = (a, b) => ds.push({ k: "dash", a, b });
/** @param {THREE.Vector3} p @param {string} text @param {string} what */
const tag = (p, text, what) => ds.push({ k: "tag", p, text, what });
/** @param {THREE.Vector3} c @param {THREE.Vector3} a @param {number} r @param {string} what */
const dia = (c, a, r, what) => ds.push({ k: "dia", c, a, r, text: "Ø " + fmt(2 * r), what });
/** @param {Pick} s @returns {Item | null} */
function item(s) {
  const id = s.type === "body" ? [...labelOf].find(([, l]) => l === s.label)?.[0] ?? -1 : ownerBody(s), g = bodies[id];
  if (!g) return null;
  const M = g.matrixWorld, box = new THREE.Box3();
  const pts = (/** @type {number[]} */ a) => Array.from({ length: a.length / 3 }, (_, i) => vec(a, i * 3).applyMatrix4(M));
  const circle = (/** @type {Circle | undefined} */ c) => c && { c: vec(c.center).applyMatrix4(M), a: vec(c.axis).transformDirection(M), r: c.r };
  if (s.type === "body") {
    const o = objects[id];
    if (!o) return null;
    box.expandByObject(o, true);
    if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
    const lb = /** @type {THREE.Box3} */ (o.geometry.boundingBox);
    return { box, obb: { box: lb, M }, pt: lb.getCenter(new THREE.Vector3()).applyMatrix4(M) };
  }
  if (s.type === "vertex") {
    const p = pts(topo.verts[s.index].point)[0];
    return { box: box.setFromPoints([p]), pt: p, vtx: p };
  }
  if (s.type === "edge") {
    const e = topo.edges[s.index], p = pts(e.points), c = circle(e.circle), end = p[p.length - 1], d = end.clone().sub(p[0]).normalize();
    const lin = !c && d.lengthSq() > 0 && p.every((q) => pointLine(q, p[0], d)[0].distanceTo(q) < 1e-4) ? { p: p[0], d } : undefined;
    return { box: box.setFromPoints(p), circ: c, lin, len: e.length ?? p[0].distanceTo(end), pt: c?.c ?? p[0].clone().add(end).multiplyScalar(0.5) };
  }
  const f = topo.faces[s.index], c = circle(f.circle);
  box.setFromPoints(pts(f.vertices));
  const pln = f.plane && { p: vec(f.plane.point).applyMatrix4(M), n: vec(f.plane.normal).transformDirection(M) };
  return { box, circ: c, pln, pt: c?.c ?? pln?.p ?? box.getCenter(new THREE.Vector3()) };
}
/** Size along the box edges; with M the box is in a local frame and the dims follow M (body pose).
 * @param {THREE.Box3} bx @param {string} name @param {THREE.Matrix4} [M] @param {string} [all] label for a combined box */
function boxDims(bx, name, M, all) {
  const { min, max } = bx, sz = bx.getSize(new THREE.Vector3()), T = M ?? new THREE.Matrix4();
  const V = (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => new THREE.Vector3(x, y, z).applyMatrix4(T);
  const D = (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => new THREE.Vector3(x, y, z).transformDirection(T);
  /** @type {[THREE.Vector3, THREE.Vector3, THREE.Vector3, number][]} */
  const axes = [
    [V(min.x, min.y, min.z), V(max.x, min.y, min.z), D(0, -1, 0), sz.x],
    [V(max.x, min.y, min.z), V(max.x, max.y, min.z), D(1, 0, 0), sz.y],
    [V(min.x, min.y, min.z), V(min.x, min.y, max.z), D(-1, -1, 0), sz.z],
  ];
  axes.forEach(([a, b, n, l], i) => { if (l > 1e-5) dim(a, b, fmt(l), n, all ? `${all} along ${"XYZ"[i]}` : `${M ? "body " : ""}${name} size along ${M ? "its local " : ""}${"XYZ"[i]}`); });
}
/** The (u, v) frame of a planar face: its range, round holes and non-round cutouts.
 * @param {Pick} s @param {{ p: THREE.Vector3, n: THREE.Vector3 }} pl @param {THREE.Box3} box @returns {Frame} */
function frame(s, { p, n }, box) {
  const f = topo.faces[s.index], M = bodies[f.body].matrixWorld, tol = 1e-4;
  const es = topo.edges.flatMap((e, i) => e.body === f.body ? [item({ type: "edge", index: i })] : []);
  const on = (/** @type {THREE.Vector3} */ q) => Math.abs(q.clone().sub(p).dot(n)) < tol;
  const big = box.clone().expandByScalar(tol);
  const u = es.filter((e) => e?.lin && flat(e.lin.d, n) && on(e.lin.p) && big.intersectsBox(e.box)).sort((a, b) => (b?.len ?? 0) - (a?.len ?? 0))[0]?.lin?.d ?? perp(n);
  u.addScaledVector(n, -u.dot(n)).normalize();
  const v = n.clone().cross(u), pv = Array.from({ length: f.vertices.length / 3 }, (_, i) => vec(f.vertices, i * 3).applyMatrix4(M));
  const rng = (/** @type {THREE.Vector3} */ w) => { const x = pv.map((q) => q.dot(w)); return /** @type {[number, number]} */ ([Math.min(...x), Math.max(...x)]); };
  const uv = (/** @type {THREE.Vector3} */ q) => /** @type {P2} */ ([q.dot(u), q.dot(v)]);
  const at = (/** @type {number} */ a, /** @type {number} */ b) => n.clone().multiplyScalar(n.dot(p)).addScaledVector(u, a).addScaledVector(v, b);
  const cs = f.loops ? f.loops.flatMap((l) => l.circle ? [{ c: vec(l.circle.center).applyMatrix4(M), a: vec(l.circle.axis).transformDirection(M), r: l.circle.r }] : [])
    : es.flatMap((e) => e?.circ && on(e.circ.c) ? [e.circ] : []);
  const hs = cs.filter((c) => Math.abs(c.a.dot(n)) > 0.999).map((c) => ({ c: uv(c.c), r: c.r }));
  const rs = (f.loops ?? []).flatMap((l) => l.pts ? [rectOf(Array.from({ length: l.pts.length / 3 }, (_, i) => uv(vec(/** @type {number[]} */ (l.pts), i * 3).applyMatrix4(M))).flat())] : []);
  return { p, n, R: [rng(u), rng(v)], hs, rs, uv, at };
}
/** @param {THREE.Vector3} d */
const axisOf = (d) => { const i = [d.x, d.y, d.z].reduce((m, x, j, a) => (Math.abs(x) > Math.abs(a[m]) ? j : m), 0); return (d.getComponent(i) < 0 ? "-" : "") + "XYZ"[i]; };
/** What the overlay shows, as plain text for the chat agent. The hovered feature stays after the pointer leaves. */
let lastHover = "", seenSent = "", seenTimer = 0;
function report() {
  clearTimeout(seenTimer);
  seenTimer = window.setTimeout(() => {
    const line = (/** @type {Dim} */ d) => "what" in d && d.what ? [`- ${d.what}: ${d.text}`] : [];
    const dl = base.flatMap(line).slice(0, 20);
    const jl = js.map((d) => "- " + d.info);
    const t = [dl.length ? "Dimensions shown:\n" + dl.join("\n") : "", jl.length ? "Joints shown:\n" + jl.join("\n") : "", lastHover].filter(Boolean).join("\n").slice(0, 3900);
    if (t !== seenSent) fetch(API + "seen", { method: "POST", body: (seenSent = t) }).catch(() => {});
  }, 300);
}
addEventListener("mjcad:project", () => ((lastHover = ""), (locked = false), report()));
/** Show only the hovered feature's dimensions and its outline on top of the base dimensions. */
function hoverDims() {
  if (!hfr || !hover) return;
  const { n, hs, rs, at } = hfr, k = hover.slice(hover.indexOf(":") + 1), f = (k[0] === "h" ? hs : rs)[+k.slice(1)];
  if (!f) return;
  const first = ds.length, mm = (/** @type {number} */ x) => +(x * 1000).toFixed(2);
  const pts = "c" in f ? Array.from({ length: 48 }, (_, j) => at(f.c[0] + f.r * Math.cos(j * Math.PI / 24), f.c[1] + f.r * Math.sin(j * Math.PI / 24)))
    : [at(...f.lo), at(f.hi[0], f.lo[1]), at(...f.hi), at(f.lo[0], f.hi[1])];
  ds.push({ k: "loop", pts });
  for (const d of featureDims(f, rs, hfr.R, hfr.hs)) {
    if (d.hole) dia(at(...d.hole.c), n, d.hole.r, d.what ?? "hole");
    else if (d.p && d.q) dim(at(...d.p), at(...d.q), fmt(d.val), undefined, d.what ?? "distance");
  }
  const c = "c" in f ? f.c : [(f.lo[0] + f.hi[0]) / 2, (f.lo[1] + f.hi[1]) / 2], w = at(c[0], c[1]), u = at(1, 0).sub(at(0, 0)), v = at(0, 1).sub(at(0, 0));
  const fi = parseInt(hover), name = labelOf.get(topo.faces[fi]?.body) ?? "?";
  const size = "c" in f ? `hole Ø ${mm(2 * f.r)} mm` : `slot ${mm(f.hi[0] - f.lo[0])} × ${mm(f.hi[1] - f.lo[1])} mm`;
  const dl = ds.slice(first).flatMap((d) => ("what" in d && d.what ? [`- ${d.what}: ${d.text}`] : []));
  lastHover = [`Hovering: ${size} on ${name} face ${fi}, centre at (${mm(w.x)}, ${mm(w.y)}, ${mm(w.z)}) mm (face u = world ${axisOf(u)}, v = world ${axisOf(v)})`, ...dl].slice(0, 10).join("\n");
}
/** @param {string | null} h @param {Frame | null} [f] */
function setHover(h, f = null) {
  if (locked || h === hover) return;
  hover = h;
  hfr = f;
  rebuild();
}
function rebuild() {
  ds = [...base];
  hoverDims();
  paint();
  report();
}
/** @param {Pick} s @param {Item} t */
function single(s, t) {
  const c = t.circ;
  const name = s.type === "body" ? s.label ?? "" : `${labelOf.get(ownerBody(s))} ${s.type} ${s.index}`;
  if (t.obb) boxDims(t.obb.box, name, t.obb.M);
  else if (!c && t.pln) boxDims(t.box, name);
  if (s.type === "face" && !c && t.pln) fr = frame(s, t.pln, t.box);
  else if (c) {
    dia(c.c, c.a, c.r, `${name} circle Ø`);
  } else if (t.len !== undefined) tag(t.pt, fmt(t.len), `${name} length`);
}
/** Distance from a point or circle centre to a line or plane, or between parallel lines, or line to parallel plane.
 * @param {Item} A @param {Item} B */
function edgeGap(A, B) {
  const q = B.circ?.c ?? B.vtx;
  if (q && A.lin) return pointLine(q, A.lin.p, A.lin.d);
  if (q && A.pln) return pointPlane(q, A.pln.p, A.pln.n);
  if (A.lin && B.lin) return axisGap(A.lin.p, A.lin.d, B.lin.p, B.lin.d);
  if (A.lin && B.pln && flat(A.lin.d, B.pln.n)) return pointPlane(A.lin.p, B.pln.p, B.pln.n);
}
/** @param {Item} A @param {Item} B */
function measure(A, B) {
  /** @type {[THREE.Vector3, THREE.Vector3]} */
  const [p, q] = (A.circ && B.circ && axisGap(A.circ.c, A.circ.a, B.circ.c, B.circ.a))
    || (A.pln && B.pln && planeGap(A.pln.p, A.pln.n, B.pln.p, B.pln.n)) || edgeGap(A, B) || edgeGap(B, A) || [A.pt, B.pt];
  const d = q.clone().sub(p), L = d.length(), c = d.toArray();
  const nm = (/** @type {Pick} */ s, /** @type {Item} */ t) => (s.type === "body" ? `body ${s.label}` : `${s.type} ${s.index}${t.circ ? " (circle)" : ""} of ${labelOf.get(ownerBody(s))}`);
  dim(p, q, fmt(L), undefined, `distance between ${nm(selection[0], A)} and ${nm(selection[1], B)}`);
  if (c.filter((x) => Math.abs(x) > L * 0.01).length < 2) return;
  let a = p;
  c.forEach((x, i) => {
    const b = a.clone().setComponent(i, q.getComponent(i));
    if (Math.abs(x) > L * 0.01) (dash(a, b), tag(a.clone().add(b).multiplyScalar(0.5), `Δ${"XYZ"[i]} ${fmt(Math.abs(x))}`, `Δ${"XYZ"[i]} part of that distance`));
    a = b;
  });
}
/** World-space joints (current pose, explode included) for the joints view. */
function jointList() {
  js = [];
  if (!showJoints || !model || !data) return;
  overlay.updateMatrixWorld(true);
  const { jnt_type: ty, jnt_bodyid: bd, jnt_limited: lim, jnt_range: rg, jnt_qposadr: qa, name_jntadr: na } = model;
  const mm = (/** @type {number} */ x) => +(x * 1000).toFixed(1), deg = (/** @type {number} */ x) => Math.round((x * 180) / Math.PI);
  for (let j = 0; j < model.njnt; j++) {
    const t = ty[j], body = bd[j];
    if (t !== HINGE && t !== SLIDE && t !== 1) continue;
    const c = vec(data.xanchor, j * 3).add(offs[body] ?? new THREE.Vector3()), ax = vec(data.xaxis, j * 3);
    const name = nameAt(na[j]) || labelOf.get(body) || "joint " + j, [lo, hi] = [rg[j * 2], rg[j * 2 + 1]], L = !!lim[j];
    const at = () => `at (${mm(c.x)}, ${mm(c.y)}, ${mm(c.z)}) mm`;
    if (t === 1) { js.push({ k: "ball", a: c, b: c, c, ax, r: 0, text: name + " ball", info: `${name} ball ${at()}` }); continue; }
    if (t === SLIDE) {
      const q = data.qpos[qa[j]], s = L ? q - lo : 0.1, e = L ? hi - q : 0.1, g = objects[body]?.geometry;
      if (g) (g.boundingBox ?? g.computeBoundingBox(), c.copy(/** @type {THREE.Box3} */ (g.boundingBox).getCenter(new THREE.Vector3()).applyMatrix4(bodies[body].matrixWorld)));
      const range = L ? `${mm(lo)}–${mm(hi)} mm` : "unlimited";
      js.push({ k: "slide", a: c.clone().addScaledVector(ax, -s), b: c.clone().addScaledVector(ax, e), c, ax, r: 0, text: `${name} slide${L ? " · " + range : ""}`, info: `${name} slide ${at()}, axis ${axisOf(ax)}, range ${range}` });
      continue;
    }
    const g = objects[body]?.geometry, M = bodies[body].matrixWorld;
    let [a, b] = [-0.05, 0.05];
    if (g) {
      if (!g.boundingBox) g.computeBoundingBox();
      const { min, max } = /** @type {THREE.Box3} */ (g.boundingBox);
      const d = Array.from({ length: 8 }, (_, i) => new THREE.Vector3(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z).applyMatrix4(M).sub(c).dot(ax));
      [a, b] = [Math.min(...d), Math.max(...d)];
    }
    const pad = (b - a) * 0.1 + 0.005, range = L ? `${deg(lo)}–${deg(hi)}°` : "unlimited";
    js.push({ k: "hinge", a: c.clone().addScaledVector(ax, a - pad), b: c.clone().addScaledVector(ax, b + pad), c, ax, r: Math.max(0.01, (b - a) * 0.15), text: `${name} hinge${L ? " · " + range : ""}`, info: `${name} hinge ${at()}, axis ${axisOf(ax)}, range ${range}` });
  }
}
/** One box around all picked bodies, in the first body's frame, measured un-exploded.
 * @param {Pick[]} sel @param {Item[]} its */
function combined(sel, its) {
  const back = (/** @type {number} */ i) => {
    const o = offs[[...labelOf].find(([, l]) => l === sel[i].label)?.[0] ?? -1];
    return o ? new THREE.Matrix4().makeTranslation(-o.x, -o.y, -o.z) : new THREE.Matrix4();
  };
  const M = /** @type {{ M: THREE.Matrix4 }} */ (its[0].obb).M, inv = back(0).multiply(M).invert(), bx = new THREE.Box3();
  its.forEach(({ obb }, k) => {
    const { min, max } = /** @type {{ box: THREE.Box3 }} */ (obb).box, W = back(k).multiply(/** @type {{ M: THREE.Matrix4 }} */ (obb).M);
    for (let i = 0; i < 8; i++) bx.expandByPoint(new THREE.Vector3(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z).applyMatrix4(W).applyMatrix4(inv));
  });
  const names = sel.map((s) => s.label), more = names.length > 5 ? ", …" : "";
  boxDims(bx, "", M, `combined size of ${sel.length} bodies (${names.slice(0, 5).join(", ")}${more})`);
}
function drawDims() {
  jointList();
  ds = [];
  fr = null;
  frames.clear();
  if (selection.length) {
    overlay.updateMatrixWorld(true);
    const its = selection.map((s) => item(s)), [A, B] = its;
    if (A) A.box.getCenter(ctr);
    if (selection.length > 1 && selection.every((s) => s.type === "body") && its.every((t) => t?.obb)) combined(selection, /** @type {Item[]} */ (its));
    else if (selection.length === 1 && A) single(selection[0], A);
    else if (selection.length === 2 && A && B) measure(A, B);
  }
  base = [...ds];
  hfr = fr;
  if (!fr) hover = null;
  hoverDims();
  paint();
  report();
}
/** Project the dimensions to screen space and redraw the SVG overlay. */
function paint() {
  svg.replaceChildren();
  if (!ds.length && !js.length) return;
  camera.updateMatrixWorld();
  const W = canvas.clientWidth, H = 18, A = 8;
  const P = (/** @type {THREE.Vector3} */ p) => {
    const q = p.clone().applyMatrix4(camera.matrixWorldInverse);
    if (q.z > -camera.near) return null;
    q.applyMatrix4(camera.projectionMatrix);
    return new V2(((q.x + 1) * W) / 2, ((1 - q.y) * canvas.clientHeight) / 2);
  };
  const mk = (/** @type {string} */ t, /** @type {Record<string, string | number>} */ at, /** @type {Element} */ to = svg) => {
    const e = document.createElementNS(NS, t);
    for (const k in at) e.setAttribute(k, String(at[k]));
    return to.appendChild(e);
  };
  const L = (/** @type {THREE.Vector2} */ p, /** @type {THREE.Vector2} */ q) => `M${p.x} ${p.y}L${q.x} ${q.y}`;
  const add = (/** @type {THREE.Vector2} */ p, /** @type {THREE.Vector2} */ u, k = 1) => p.clone().addScaledVector(u, k);
  const arrow = (/** @type {THREE.Vector2} */ t, /** @type {THREE.Vector2} */ u) => {
    const b = add(t, u, -A), w = new V2(-u.y, u.x).multiplyScalar(3);
    return `M${t.x} ${t.y}L${b.x + w.x} ${b.y + w.y}L${b.x - w.x} ${b.y - w.y}Z`;
  };
  const c = P(ctr);
  const lab = document.createDocumentFragment(), seen = /** @type {{ c: THREE.Vector2, w: number }[]} */ ([]);
  let m = "", x = "", z = "", lp = "";
  /** Put the label at the first free candidate; give up gracefully to the first one.
   * @param {string} text @param {{ c: THREE.Vector2, lead?: string }[]} cs @param {number} w @param {Dim} d */
  const place = (text, cs, w, d) => {
    const k = cs.find((o) => !seen.some((r) => Math.abs(r.c.x - o.c.x) < (r.w + w) / 2 && Math.abs(r.c.y - o.c.y) < H)) ?? cs[0];
    seen.push({ c: k.c, w });
    m += k.lead ?? "";
    const g = mk("g", {}, /** @type {any} */ (lab));
    mk("rect", { x: k.c.x - w / 2, y: k.c.y - H / 2, width: w, height: H, rx: 4, fill: "#fff", stroke: BLUE, "stroke-width": 1 }, g);
    const t = mk("text", { x: k.c.x, y: k.c.y, "text-anchor": "middle", "dominant-baseline": "central", fill: "#111", "font-size": 12, "font-weight": 500, "font-family": "system-ui, sans-serif" }, g);
    t.textContent = text;
  };
  const width = (/** @type {Exclude<Dim, { k: "dash" } | { k: "loop" }>} */ d) => ruler.measureText(d.text).width + 10;
  /** Candidates: slide along u, then step sideways.
   * @param {THREE.Vector2} p @param {THREE.Vector2} u @param {number} w */
  const around = (p, u, w) => {
    const v = new V2(-u.y, u.x), s = Math.abs(u.x) * w + Math.abs(u.y) * H + 4, t = Math.abs(v.x) * w + Math.abs(v.y) * H + 2;
    return [0, 1, -1].flatMap((j) => [0, 1, -1, 2, -2].map((i) => ({ c: add(add(p, u, i * s), v, j * t) })));
  };
  for (const d of [...ds].sort((p, q) => +(q.k === "dia") - +(p.k === "dia"))) {
    if (d.k === "loop") {
      const q = d.pts.map(P);
      if (q.every((x) => x)) lp += "M" + q.map((x) => `${x?.x} ${x?.y}`).join("L") + "Z";
    } else if (d.k === "tag") {
      const p = P(d.p);
      if (p) place(d.text, around(p, new V2(1, 0), width(d)), width(d), d);
    } else if (d.k === "dash") {
      const p = P(d.a), q = P(d.b);
      if (p && q) z += L(p, q);
    } else if (d.k === "dia") {
      const p = P(d.c), e1 = perp(d.a), e2 = d.a.clone().cross(e1), w = width(d);
      const ring = Array.from({ length: 24 }, (_, i) => P(d.c.clone().addScaledVector(e1, d.r * Math.cos(i * Math.PI / 12)).addScaledVector(e2, d.r * Math.sin(i * Math.PI / 12)))).filter((q) => q !== null);
      if (!p || !ring.length) continue;
      place(d.text, [[1, -1], [-1, -1], [1, 1], [-1, 1]].map(([sx, sy]) => {
        const D = new V2(sx, sy).normalize(), s = ring.reduce((a, b) => (b.clone().sub(p).dot(D) > a.clone().sub(p).dot(D) ? b : a)), knee = add(s, D, 30), end = add(knee, new V2(sx, 0), 10);
        return { c: add(end, new V2(sx, 0), w / 2 + 1), lead: L(s, knee) + `L${end.x} ${end.y}` + arrow(s, D.clone().negate()) };
      }), w, d);
    } else {
      const pa = P(d.a), pb = P(d.b);
      if (!pa || !pb) continue;
      const mid = pa.clone().add(pb).multiplyScalar(0.5), out = c ? mid.clone().sub(c) : new V2(0, -1);
      let qa = pa, qb = pb, o = new V2(), side = 1;
      if (d.n) {
        const pn = P(d.a.clone().addScaledVector(d.n, d.a.distanceTo(d.b)));
        o = pn ? pn.sub(pa) : o;
        if (o.length() < 3) o.set(pb.y - pa.y, pa.x - pb.x);
        if (o.dot(out) < 0) o.negate();
        o.normalize();
        qa = add(pa, o, 20);
        qb = add(pb, o, 20);
        x += L(add(pa, o, 3), add(qa, o, 4)) + L(add(pb, o, 3), add(qb, o, 4));
      }
      const len = qa.distanceTo(qb), w = width(d);
      if (len < 4) continue;
      const u = qb.clone().sub(qa).divideScalar(len), v = new V2(-u.y, u.x), mm = qa.clone().add(qb).multiplyScalar(0.5);
      if (len >= w + 2 * A + 4) {
        m += L(qa, qb) + arrow(qa, u.clone().negate()) + arrow(qb, u);
        place(d.text, around(mm, u, w), w, d);
      } else {
        side = v.dot(out) < 0 ? -1 : 1;
        m += L(add(qa, u, -18), add(qb, u, 18)) + arrow(qa, u) + arrow(qb, u.clone().negate());
        place(d.text, around(add(mm, v, side * (Math.abs(v.x) * w / 2 + Math.abs(v.y) * H / 2 + 5)), u, w), w, d);
      }
    }
  }
  mk("path", { d: lp, stroke: BLUE, "stroke-width": locked ? 2.5 : 1, "stroke-opacity": locked ? 1 : 0.8, fill: "none" });
  mk("path", { d: x, stroke: BLUE, "stroke-width": 1, fill: "none" });
  mk("path", { d: z, stroke: BLUE, "stroke-width": 1.5, "stroke-dasharray": "5 4", fill: "none" });
  mk("path", { d: m, stroke: BLUE, "stroke-width": 1.5, "stroke-linejoin": "round", fill: BLUE });
  let jd = "", jf = "", jz = "";
  const jlab = document.createDocumentFragment();
  for (const d of js) {
    const p = P(d.a), q = P(d.b), o = P(d.c);
    if (!p || !q || !o) continue;
    let tip = o, dy = -14;
    if (d.k === "ball") mk("circle", { cx: o.x, cy: o.y, r: 6, fill: "none", stroke: ORANGE_CSS, "stroke-width": 2 }, /** @type {any} */ (jlab));
    else if (d.k === "slide") {
      const u = q.clone().sub(p), l = u.length();
      if (l > 2 * A) { u.divideScalar(l); jd += L(p, q); jf += arrow(p, u.clone().negate()) + arrow(q, u); }
      tip = add(p, q.clone().sub(p), 0.5);
    } else {
      jz += L(p, q);
      const e1 = perp(d.ax), e2 = d.ax.clone().cross(e1);
      const arc = Array.from({ length: 18 }, (_, i) => P(d.b.clone().addScaledVector(e1, d.r * Math.cos(0.5 + i * 0.3)).addScaledVector(e2, d.r * Math.sin(0.5 + i * 0.3))));
      if (arc.every((x) => x)) {
        const pts = /** @type {THREE.Vector2[]} */ (arc), u = pts[17].clone().sub(pts[16]).normalize();
        jd += "M" + pts.map((x) => `${x.x} ${x.y}`).join("L");
        jf += arrow(pts[17], u);
      }
      tip = q;
    }
    const w = ruler.measureText(d.text).width + 10;
    mk("rect", { x: tip.x - w / 2, y: tip.y + dy - H / 2, width: w, height: H, rx: 4, fill: "#fff", stroke: ORANGE_CSS }, /** @type {any} */ (jlab));
    mk("text", { x: tip.x, y: tip.y + dy, "text-anchor": "middle", "dominant-baseline": "central", fill: "#111", "font-size": 12, "font-weight": 500, "font-family": "system-ui, sans-serif" }, /** @type {any} */ (jlab)).textContent = d.text;
  }
  mk("path", { d: jz, stroke: ORANGE_CSS, "stroke-width": 1.5, "stroke-dasharray": "6 4", fill: "none" });
  mk("path", { d: jd, stroke: ORANGE_CSS, "stroke-width": 1.5, fill: "none", "stroke-linejoin": "round" });
  mk("path", { d: jf, stroke: ORANGE_CSS, "stroke-width": 1, fill: ORANGE_CSS });
  svg.append(lab, jlab);
}
addEventListener("mjcad:units", drawDims);

function update() {
  if (!data) return;
  const bp = data.xpos, br = data.xmat;
  bodies.forEach((g, i) => {
    const p = i * 3, r = i * 9;
    g.matrix.set(
      br[r], br[r + 1], br[r + 2], bp[p],
      br[r + 3], br[r + 4], br[r + 5], bp[p + 1],
      br[r + 6], br[r + 7], br[r + 8], bp[p + 2],
      0, 0, 0, 1,
    );
    const o = offs[i];
    if (o) g.matrix.setPosition(bp[p] + o.x, bp[p + 1] + o.y, bp[p + 2] + o.z);
    g.matrixWorldNeedsUpdate = true;
  });
}

/** @param {THREE.Object3D} group */
function clear(group) {
  group.traverse((o) => /** @type {THREE.Mesh} */ (o).geometry?.dispose());
  group.clear();
}

/** @param {number} a */
function nameAt(a) {
  const n = model?.names;
  return new TextDecoder().decode(n.subarray(a, n.indexOf(0, a)));
}
/** @param {number} b */
const bodyName = (b) => nameAt(model?.name_bodyadr[b]);

/** @param {MjModel} m */
const layout = (m) => [m.nbody, m.njnt, m.neq, ...m.jnt_type, ...m.jnt_bodyid, ...m.jnt_axis, ...m.jnt_pos].join();

let reframe = false;
addEventListener("mjcad:project", () => (reframe = true));

/** @param {boolean} first */
async function load(first) {
  pill("load", "Downloading model…");
  try {
    await loadInner(first);
  } finally {
    pill("load", null);
    pill("open", null);
  }
}

/** @param {boolean} first */
async function loadInner(first) {
  const [mjb, t] = await Promise.all([
    fetchRetry("model.mjb", (r) => r.arrayBuffer()),
    fetchRetry("topology.json", (r) => r.json()),
  ]);
  pill("load", "Loading");
  topo = { verts: [], ...t };
  const vfs = new mj.MjVFS();
  vfs.addBuffer("model.mjb", new Uint8Array(mjb));
  setPlay(false);
  const kept = model && data && { key: layout(model), qpos: data.qpos.slice(), qvel: data.qvel.slice() };
  pin = null;
  data?.delete();
  model?.delete();
  model = mj.MjModel.from_binary_path("model.mjb", vfs);
  vfs.delete();
  data = new mj.MjData(model);
  playBtn.disabled = !model.nu;
  resetBtn.disabled = !model.njnt;
  buildMotors(model);
  if (kept?.key === layout(model)) {
    data.qpos.set(kept.qpos);
    data.qvel.set(kept.qvel);
  }
  mj.mj_kinematics(model, data);
  clear(overlay);
  bodies = Array.from({ length: model.nbody }, () => {
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    overlay.add(g);
    return g;
  });
  // one merged mesh per body, baked into the body frame; hoist the wasm arrays (each property read copies)
  const { geom_type: gt, geom_group: gg, geom_dataid: gd, geom_bodyid: gb, geom_pos: gp, geom_quat: gq,
    mesh_vert: mv, mesh_face: mf, mesh_vertadr: va, mesh_faceadr: fa, mesh_facenum: fn } = model;
  const isMesh = (/** @type {number} */ i) => gt[i] === MESH && gg[i] !== 3;
  /** @type {Map<number, { p: Float32Array, o: number }>} */
  const buf = new Map();
  for (let i = 0; i < model.ngeom; i++) if (isMesh(i)) {
    const n = fn[gd[i]] * 9, b = buf.get(gb[i]);
    if (b) b.p = new Float32Array(b.p.length + n);
    else buf.set(gb[i], { p: new Float32Array(n), o: 0 });
  }
  const q = new THREE.Quaternion(), off = new THREE.Vector3(), v = new THREE.Vector3();
  for (let i = 0; i < model.ngeom; i++) if (isMesh(i)) {
    const id = gd[i], b = /** @type {{ p: Float32Array, o: number }} */ (buf.get(gb[i]));
    q.set(gq[i * 4 + 1], gq[i * 4 + 2], gq[i * 4 + 3], gq[i * 4]);
    off.fromArray(gp, i * 3);
    for (let k = fa[id] * 3; k < (fa[id] + fn[id]) * 3; k++, b.o += 3) {
      const a = (va[id] + mf[k]) * 3;
      v.set(mv[a], mv[a + 1], mv[a + 2]).applyQuaternion(q).add(off).toArray(b.p, b.o);
    }
  }
  objects = [];
  for (const [body, { p }] of buf) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(p, 3));
    geometry.computeVertexNormals();
    const mesh = new THREE.Mesh(geometry, material);
    mesh.matrixAutoUpdate = false;
    objects[body] = mesh;
    bodies[body].add(mesh);
  }
  faceMeshes = topo.faces.map((f) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(f.vertices, 3));
    g.setIndex(f.triangles);
    const m = new THREE.Mesh(g, faceMat);
    bodies[f.body].add(m);
    return m;
  });
  /** @type {Map<number, { pos: number[], ids: number[] }>} */
  const by = new Map();
  topo.edges.forEach((e, i) => {
    let b = by.get(e.body);
    if (!b) by.set(e.body, (b = { pos: [], ids: [] }));
    const n = b.pos.length;
    seg(e.points, b.pos);
    for (let k = n; k < b.pos.length; k += 6) b.ids.push(i);
  });
  edgeLines = [...by].map(([body, { pos, ids }]) => {
    const l = lines(pos, edgeMat);
    l.userData = { body, ids };
    bodies[body].add(l);
    return l;
  });
  edgeHi = [];
  vertHi = [];
  labelOf = new Map();
  objects.forEach((o, b) => o && b && labelOf.set(b, bodyName(b)));
  const order = [...new Set(topo.faces.map((f) => f.body))];
  list = [...labelOf].map(([id, label]) => ({ label, index: order.indexOf(id) })).sort((a, b) => a.index - b.index);
  const known = new Set(list.map((b) => b.label));
  for (const h of hidden) if (list.length < 2 || !known.has(h)) hidden.delete(h);
  bodyMat.forEach((m) => m.dispose());
  bodyMat = new Map(list.length ? [...labelOf].map(([id, label]) => {
    const hw = leaf(label).startsWith("hw_");
    return [id, new THREE.MeshStandardMaterial({ color: hw ? 0xaab2ba : PALETTE[order.indexOf(id) % PALETTE.length],
      roughness: hw ? 0.35 : 0.6, metalness: hw ? 0.8 : 0, ...matOpts })];
  }) : []);
  objects.forEach((o, b) => o && (o.material = bodyMat.get(b) ?? material));
  selection = [];
  offs = [];
  centres = [];
  refreshSelection();
  update();
  const box = new THREE.Box3();
  overlay.updateMatrixWorld(true);
  for (const obj of objects) if (obj) box.expandByObject(obj);
  modelBox = box;
  objects.forEach((o, b) => o && (centres[b] = new THREE.Box3().expandByObject(o).getCenter(new THREE.Vector3())));
  applyExplode();
  secBtn.disabled = expBtn.disabled = box.isEmpty();
  jntBtn.disabled = box.isEmpty() || !model.njnt;
  if (box.isEmpty()) section = null;
  applySection();
  if (box.isEmpty()) {
    reframe = true;
    return;
  }
  if (!first && !reframe) return;
  reframe = false;
  fit();
}

function fit() {
  const center = modelBox.getCenter(new THREE.Vector3());
  const size = modelBox.getSize(new THREE.Vector3()).length();
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(size, -size, size * 0.7).multiplyScalar(3));
  dirty = true;
}

const events = new EventSource(API + "events");
version = Number((await new Promise((r) => events.addEventListener("version", r, { once: true }))).data);
await load(true);
let queue = Promise.resolve();
events.addEventListener("version", (e) => {
  queue = queue.then(async () => {
    const v = Number(e.data);
    if (v === version) return;
    version = v;
    await load(false);
    dispatchEvent(new Event("mjcad:version"));
  });
});
events.addEventListener("progress", (e) => pill("progress", e.data));
events.addEventListener("status", (e) => dispatchEvent(new CustomEvent("mjcad:status", { detail: e.data })));
events.addEventListener("snapshot", () => { queue = queue.then(() => {
  renderer.render(scene, camera);
  const k = Math.min(1, 1024 / Math.max(canvas.width, canvas.height));
  const out = document.createElement("canvas");
  out.width = Math.round(canvas.width * k);
  out.height = Math.round(canvas.height * k);
  out.getContext("2d")?.drawImage(canvas, 0, 0, out.width, out.height);
  out.toBlob((b) => b && fetch(API + "snapshot", { method: "POST", body: new Blob([b]) }).catch(() => {}), "image/png");
}); });

const gridMat = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  polygonOffset: true,
  polygonOffsetFactor: 1,
  polygonOffsetUnits: 1,
  uniforms: { uFade: { value: 1 }, uT: { value: new THREE.Vector2() } },
  vertexShader: "varying vec2 p; void main() { vec4 w = modelMatrix * vec4(position, 1.); p = w.xy; gl_Position = projectionMatrix * viewMatrix * w; }",
  fragmentShader: `varying vec2 p; uniform float uFade; uniform vec2 uT;
float line(float s) {
  vec2 w = fwidth(p) / s, g = abs(fract(p / s - .5) - .5) / w;
  return (1. - min(min(g.x, g.y), 1.)) * (1. - smoothstep(.04, .12, max(w.x, w.y)));
}
void main() {
  float a = max(max(line(.01) * .25, line(.1) * .5), line(1.) * .5) * (1. - smoothstep(.3, 1., length(p - uT) / uFade));
  if (a < .003) discard;
  gl_FragColor = vec4(vec3(.55), a * .6);
}`,
});
const grid = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), gridMat);
scene.add(grid);

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  paint();
  dirty = true;
}
new ResizeObserver(resize).observe(canvas);
resize();

/** @param {boolean} on */
function setPlay(on) {
  playing = on && !!model?.nu;
  showMotors();
  if (data && model) {
    for (let i = 0; i < model.nu; i++) data.ctrl[i] = playing ? speeds[i] : 0;
    if (!playing) data.qvel.fill(0);
  }
  document.getElementById("play-icon")?.classList.toggle("hidden", playing);
  document.getElementById("pause-icon")?.classList.toggle("hidden", !playing);
  dirty = true;
}
addEventListener("mjcad:project", () => setPlay(false));
playBtn.onclick = () => (setPlay(!playing), playBtn.blur());
function resetPose() {
  if (!model || !data) return;
  mj.mj_resetData(model, data);
  for (let i = 0; i < model.nu; i++) data.ctrl[i] = playing ? speeds[i] : 0;
  mj.mj_kinematics(model, data);
  update();
  drawDims();
  dirty = true;
}
resetBtn.onclick = () => (resetPose(), resetBtn.blur());
const STEP = Math.PI / 18;
/** @param {THREE.Vector3} axis @param {number} a */
function orbit(axis, a) {
  const o = camera.position.clone().sub(controls.target).applyAxisAngle(axis, a);
  camera.position.copy(controls.target).add(o);
}
/** @param {number} x @param {number} y */
function pan(x, y) {
  const d = camera.position.distanceTo(controls.target) * 0.1;
  const v = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(x * d)
    .addScaledVector(new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1), y * d);
  camera.position.add(v);
  controls.target.add(v);
}
/** @param {number} k */
const zoom = (k) => camera.position.sub(controls.target).multiplyScalar(k).add(controls.target);
const tilt = () => camera.up.clone().cross(camera.position.clone().sub(controls.target)).normalize();
/** @type {Record<string, () => void>} */
const keys = {
  h: () => orbit(camera.up, -STEP), l: () => orbit(camera.up, STEP),
  j: () => orbit(tilt(), STEP), k: () => orbit(tilt(), -STEP),
  H: () => pan(-1, 0), L: () => pan(1, 0), J: () => pan(0, -1), K: () => pan(0, 1),
  "+": () => zoom(0.85), "=": () => zoom(0.85), "-": () => zoom(1 / 0.85),
  f: () => !modelBox.isEmpty() && fit(),
  Escape: () => ((selection = []), refreshSelection()),
  b: () => {
    if (list.length < 2) return;
    showBodies = true;
    renderBodies();
    const sel = new Set(selLabels());
    cursor = Math.max(0, visible.findIndex((v) => "label" in v && sel.has(v.label)));
    bodiesCard.focus();
    renderBodies(true);
  },
  x: () => selLabels().length && toggleHide(selLabels()),
  o: () => selLabels().length && isolate(selLabels()),
  s: () => secBtn.click(),
  e: () => expBtn.click(),
  g: () => jntBtn.click(),
  r: resetPose,
  B: () => bodiesBtn.click(),
  " ": () => model?.nu && setPlay(!playing),
};
addEventListener("keydown", (e) => {
  if ((vimOff() && e.key !== " ") || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || (e.target instanceof Element && e.target.closest("input,textarea,select,button,[contenteditable],#bodies"))) return;
  const f = Object.hasOwn(keys, e.key) && keys[e.key];
  if (!f) return;
  e.preventDefault();
  f();
  dirty = true;
});

function step() {
  if (!model || !data || (!pin && !playing && performance.now() > until)) return false;
  const dt = model.opt.timestep, n = Math.max(1, Math.round(1 / 60 / dt));
  const dq = pin ? (pin.target - data.qpos[pin.adr]) / n : 0;
  for (let i = 0; i < n; i++) {
    if (pin) for (const [d, k] of pin.drive) data.qvel[d] = (k * dq) / dt;
    mj.mj_step(model, data);
  }
  mj.mj_kinematics(model, data);
  return true;
}

controls.addEventListener("change", () => (dirty = true, paint()));
renderer.setAnimationLoop(() => {
  const moved = step();
  if (moved) (update(), drawDims());
  controls.update();
  if (!moved && !dirty) return;
  dirty = false;
  grid.position.set(controls.target.x, controls.target.y, 0);
  gridMat.uniforms.uT.value.set(controls.target.x, controls.target.y);
  gridMat.uniforms.uFade.value = Math.min(90, camera.position.distanceTo(controls.target) * 6);
  renderer.render(scene, camera);
});

const raycaster = new THREE.Raycaster();
/** @type {[number, number] | null} */
let down = null;
const rect = document.createElement("div");
rect.style.cssText = "position:fixed;border:1px dashed #f80;background:#f803;pointer-events:none";
/** @param {PointerEvent} e @param {[number, number]} down */
const bounds = (e, down) => [Math.min(e.clientX, down[0]), Math.min(e.clientY, down[1]), Math.max(e.clientX, down[0]), Math.max(e.clientY, down[1])];
let boxing = false;
/** @param {PointerEvent} e */
function setRay(e) {
  const r = canvas.getBoundingClientRect();
  raycaster.setFromCamera(
    new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1),
    camera,
  );
}
/** Pointer position along the pinned joint: angle (hinge) or distance (slide), or null if the ray misses.
 * @param {Pin} p @param {PointerEvent} e */
function jointValue(p, e) {
  setRay(e);
  const { origin, direction } = raycaster.ray;
  if (p.hinge) {
    const v = raycaster.ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(p.ax, p.a), new THREE.Vector3());
    return v && Math.atan2(v.sub(p.a).dot(p.e2), v.dot(p.e1));
  }
  const w = origin.clone().sub(p.a), b = direction.dot(p.ax), den = 1 - b * b;
  return den < 1e-6 ? null : (p.ax.dot(w) - b * direction.dot(w)) / den;
}
/** Dofs and velocity ratios that follow joint j through joint equalities (q1 = r * q2), transitively.
 * @param {MjModel} m @param {MjData} d @param {number} j @returns {[number, number][]} */
function coupled(m, d, j) {
  const { eq_type, eq_obj1id: o1, eq_obj2id: o2, eq_data, jnt_dofadr } = m;
  const k = new Map([[j, 1]]), todo = [j];
  for (const a of todo) for (let e = 0; e < m.neq; e++) {
    const r = eq_data[e * mj.mjNEQDATA + 1];
    if (eq_type[e] !== mj.mjtEq.mjEQ_JOINT.value || !d.eq_active[e] || !r) continue;
    const [from, to, ratio] = o1[e] === a ? [o1[e], o2[e], 1 / r] : o2[e] === a ? [o2[e], o1[e], r] : [];
    if (to === undefined || k.has(to)) continue;
    k.set(to, /** @type {number} */ (k.get(from)) * ratio);
    todo.push(to);
  }
  return [...k].map(([i, x]) => [jnt_dofadr[i], x]);
}
/** @param {PointerEvent} e @returns {Pin | null} */
function startPin(e) {
  if (!model || !data) return null;
  setRay(e);
  overlay.updateMatrixWorld(true);
  const hit = pick(raycaster.intersectObjects(live(faceMeshes, topo.faces)));
  if (!hit) return null;
  const body = topo.faces[faceMeshes.indexOf(/** @type {THREE.Mesh} */ (hit.object))].body;
  for (let j = 0; j < model.njnt; j++) {
    const t = model.jnt_type[j];
    if (model.jnt_bodyid[j] !== body || (t !== HINGE && t !== SLIDE)) continue;
    const a = new THREE.Vector3().fromArray(data.xanchor, j * 3);
    const ax = new THREE.Vector3().fromArray(data.xaxis, j * 3);
    const e1 = ax.clone().cross(Math.abs(ax.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0)).normalize();
    const adr = model.jnt_qposadr[j], q0 = data.qpos[adr];
    /** @type {Pin} */
    const p = { dof: model.jnt_dofadr[j], adr, drive: coupled(model, data, j), hinge: t === HINGE, a, ax, e1, e2: ax.clone().cross(e1), from: 0, prev: 0, q0, acc: 0, target: q0 };
    const v = jointValue(p, e);
    if (v === null) return null;
    p.from = p.prev = v;
    return p;
  }
  return null;
}
/** @type {{ x: number, y: number, body: number, level: number, sel: Pick[] } | null} */
let drill = null;
const TOL = 8;
/** Pixel distance from the pointer to a point or polyline of a body, Infinity if clipped.
 * @param {PointerEvent} e @param {number} body @param {number[]} p @param {boolean} line */
function pxDist(e, body, p, line) {
  const r = canvas.getBoundingClientRect(), v = new THREE.Vector3();
  /** @type {([number, number] | null)[]} */
  const s = [];
  for (let i = 0; i < p.length; i += 3) {
    v.set(p[i], p[i + 1], p[i + 2]).applyMatrix4(bodies[body].matrixWorld);
    const ok = kept(v);
    v.project(camera);
    s.push(ok ? [((v.x + 1) / 2) * r.width + r.left, ((1 - v.y) / 2) * r.height + r.top] : null);
  }
  let best = Infinity;
  s.forEach((a, i) => {
    const b = line ? s[i + 1] : a;
    if (!a || !b) return;
    const dx = b[0] - a[0], dy = b[1] - a[1], px = e.clientX - a[0], py = e.clientY - a[1];
    const t = dx || dy ? THREE.MathUtils.clamp((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1) : 0;
    best = Math.min(best, Math.hypot(px - t * dx, py - t * dy));
  });
  return best;
}
/** @template {{ body: number }} T @param {PointerEvent} e @param {number} body @param {T[]} arr @param {(t: T) => number[]} pts @param {boolean} line */
function nearest(e, body, arr, pts, line) {
  let best = TOL, k = -1;
  arr.forEach((t, i) => {
    const d = t.body === body && pxDist(e, body, pts(t), line);
    if (d !== false && d < best) (best = d, (k = i));
  });
  return k;
}
/** Smallest visible body whose screen box, grown by 6 px, holds the pointer; area is of the plain box.
 * @param {PointerEvent} e @returns {Map<number, number>} body -> screen area, for bodies near the pointer */
function nearBodies(e) {
  const r = canvas.getBoundingClientRect(), out = new Map();
  for (const [b] of labelOf) {
    const o = objects[b];
    if (!o || ghost(b)) continue;
    const bb = new THREE.Box3().setFromObject(o);
    const pts = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => new THREE.Vector3(i & 1 ? bb.max.x : bb.min.x, i & 2 ? bb.max.y : bb.min.y, i & 4 ? bb.max.z : bb.min.z).project(camera));
    if (pts.some((p) => p.z > 1)) continue;
    const xs = pts.map((p) => ((p.x + 1) / 2) * r.width + r.left), ys = pts.map((p) => ((1 - p.y) / 2) * r.height + r.top);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    if (e.clientX >= x0 - 6 && e.clientX <= x1 + 6 && e.clientY >= y0 - 6 && e.clientY <= y1 + 6) out.set(b, (x1 - x0) * (y1 - y0));
  }
  return out;
}
/** Pick at a level (0 face, 1 edge, 2 vertex, 3 body) for the body under the cursor.
 * @param {number} lv @param {number} body @param {number} fi @param {PointerEvent} e @returns {Pick | null} */
function candidate(lv, body, fi, e) {
  const face = fi >= 0 && topo.faces[fi].body === body ? fi : -1;
  /** @type {Pick["type"][]} */
  const types = ["face", "edge", "vertex"];
  const index = [() => face, () => nearest(e, body, topo.edges, (t) => t.points, true), () => nearest(e, body, topo.verts, (t) => t.point, false), () => -1][lv]();
  if (lv < 3) return index >= 0 ? { type: types[lv], index } : null;
  const label = labelOf.get(body);
  return label ? { type: "body", index: list.find((b) => b.label === label)?.index ?? 0, label } : face >= 0 ? { type: "face", index: face } : null;
}
canvas.addEventListener("pointerdown", (e) => {
  down = [e.clientX, e.clientY];
  boxing = e.shiftKey;
  pin = boxing || expRange.value !== "0" ? null : startPin(e);
  controls.enabled = !boxing && !pin;
  if (pin) canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  if (pin) {
    const v = jointValue(pin, e);
    if (v === null) return;
    const d = v - pin.prev;
    pin.acc += pin.hinge ? Math.atan2(Math.sin(d), Math.cos(d)) : d;
    pin.prev = v;
    pin.target = pin.q0 + pin.acc;
    return;
  }
  if (!down || !boxing || Math.hypot(e.clientX - down[0], e.clientY - down[1]) <= 4) return;
  const [x0, y0, x1, y1] = bounds(e, down);
  Object.assign(rect.style, { left: x0 + "px", top: y0 + "px", width: x1 - x0 + "px", height: y1 - y0 + "px" });
  document.body.append(rect);
});
let hoverEv = /** @type {PointerEvent | null} */ (null), hoverRaf = 0;
/** @type {{ id: number, fi: number, F: Frame } | null} */ let lastFace = null;
canvas.addEventListener("pointermove", (e) => {
  hoverEv = e;
  hoverRaf ||= requestAnimationFrame(() => {
    hoverRaf = 0;
    const ev = hoverEv, h = ev && !ev.buttons ? featureAt(ev) : null;
    setHover(h?.key ?? null, h?.F);
  });
});
/** The hole or slot under the pointer on the single selected body or face, as { key, F }.
 * @param {PointerEvent} ev */
function featureAt(ev) {
  if (selection.length !== 1) return null;
  const s = selection[0];
  setRay(ev);
  let F = fr, fi = s.type === "face" ? s.index : -1;
  if (s.type === "body") {
    const id = [...labelOf].find(([, l]) => l === s.label)?.[0];
    const hit = pick(raycaster.intersectObjects(faceMeshes.filter((_, i) => topo.faces[i].body === id)));
    fi = hit ? faceMeshes.indexOf(/** @type {THREE.Mesh} */ (hit.object)) : -1;
    if (fi >= 0 && topo.faces[fi].body === id && !frames.has(fi)) {
      const t = item({ type: "face", index: fi });
      frames.set(fi, t?.pln && !t.circ ? frame({ type: "face", index: fi }, t.pln, t.box) : null);
    }
    F = topo.faces[fi]?.body === id ? frames.get(fi) ?? null : null;
    // ponytail: over a hole the ray hits its round wall or nothing, so keep the last flat face of this body.
    if (F && id !== undefined) lastFace = { id, fi, F };
    else if (lastFace && lastFace.id === id) ({ fi, F } = lastFace);
  }
  if (!F) return null;
  const pt = raycaster.ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(F.n, F.p), new THREE.Vector3());
  if (!pt) return null;
  const px = (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * pt.distanceTo(camera.position)) / canvas.clientHeight;
  const f = pickFeature(F.uv(pt), F.hs, F.rs, Math.max(0.002, 12 * px));
  return f ? { key: fi + ":" + ("c" in f ? "h" + F.hs.indexOf(f) : "r" + F.rs.indexOf(f)), F } : null;
}
canvas.addEventListener("pointerleave", () => setHover(null));
canvas.addEventListener("pointerup", (e) => {
  const boxed = boxing;
  boxing = false;
  if (pin && data) data.qvel.fill(0);
  if (pin) until = performance.now() + 500;
  pin = null;
  controls.enabled = true;
  rect.remove();
  if (!down) return;
  const drag = Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4;
  const [x0, y0, x1, y1] = bounds(e, down);
  if (drag && boxed) {
    // ponytail: no occlusion test, hidden/back faces and edges are selected too; add a depth check if it bothers.
    const r = canvas.getBoundingClientRect();
    overlay.updateMatrixWorld(true);
    const v = new THREE.Vector3();
    /** @param {number[]} a @param {number} body */
    const inside = (a, body) => {
      for (let i = 0; i < a.length; i += 3) {
        v.set(a[i], a[i + 1], a[i + 2]).applyMatrix4(bodies[body].matrixWorld);
        if (!kept(v)) return false;
        v.project(camera);
        const px = ((v.x + 1) / 2) * r.width + r.left, py = ((1 - v.y) / 2) * r.height + r.top;
        if (px < x0 || px > x1 || py < y0 || py > y1) return false;
      }
      return true;
    };
    /** @param {Pick["type"]} type @param {number} i */
    const add = (type, i) => {
      if (!selection.some((s) => s.type === type && s.index === i)) selection.push({ type, index: i });
    };
    topo.faces.forEach((f, i) => !ghost(f.body) && inside(f.vertices, f.body) && add("face", i));
    topo.edges.forEach((e, i) => !ghost(e.body) && inside(e.points, e.body) && add("edge", i));
    topo.verts.forEach((p, i) => !ghost(p.body) && inside(p.point, p.body) && add("vertex", i));
    refreshSelection();
  }
  if (drag) return;
  const h = e.shiftKey ? null : featureAt(e);
  if (h || locked) {
    const was = locked && h?.key === hover;
    [hover, hfr, locked] = [h?.key ?? null, h?.F ?? null, !!h && !was];
    rebuild();
    if (h) return;
  }
  setRay(e);
  raycaster.params.Line.threshold = camera.position.distanceTo(controls.target) * 0.01;
  overlay.updateMatrixWorld(true);
  const face = pick(raycaster.intersectObjects(live(faceMeshes, topo.faces)));
  const edge = pick(raycaster.intersectObjects(edgeLines.filter((l) => !ghost(l.userData.body))));
  const fi = face ? faceMeshes.indexOf(/** @type {THREE.Mesh} */ (face.object)) : -1;
  let body = edge && (!face || edge.distance <= face.distance + raycaster.params.Line.threshold)
    ? topo.edges[edge.object.userData.ids[(edge.index ?? 0) / 2]].body
    : fi >= 0 ? topo.faces[fi].body : -1;
  const near = nearBodies(e);
  const [small, area] = [...near].sort((a, b) => a[1] - b[1])[0] ?? [-1, 0];
  if (small >= 0 && small !== body && (body < 0 || (near.get(body) ?? 0) > 10 * area)) body = small;
  if (body < 0) {
    if (!e.shiftKey) selection = [];
    drill = null;
    refreshSelection();
    return;
  }
  const lv0 = drill?.level ?? 3;
  const again = !e.shiftKey && drill?.sel === selection && selection.length === 1 && drill.body === body && Math.hypot(e.clientX - drill.x, e.clientY - drill.y) < 6;
  const order = e.shiftKey ? [lv0, 3] : again ? [1, 2, 3, 4].map((k) => (lv0 + k) % 4) : [3];
  /** @type {Pick | null} */
  let hit = null;
  let level = 3;
  for (const l of order) if ((hit = candidate(l, body, fi, e))) { level = l; break; }
  /** @param {Pick} s */
  const same = (s) => hit && s.type === hit.type && s.index === hit.index;
  if (e.shiftKey) {
    if (hit) selection = selection.some(same) ? selection.filter((s) => !same(s)) : [...selection, hit];
  } else selection = hit ? [hit] : [];
  drill = hit ? { x: e.clientX, y: e.clientY, body, level, sel: selection } : null;
  refreshSelection();
});
