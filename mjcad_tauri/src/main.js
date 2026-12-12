import loadMujoco from "@mujoco/mujoco";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { API, fetchRetry } from "./api.js";

const MESH = 7, SLIDE = 2, HINGE = 3;

/**
 * @typedef {import("@mujoco/mujoco").MjModel} MjModel
 * @typedef {import("@mujoco/mujoco").MjData} MjData
 * @typedef {{ type: "face" | "edge" | "body", index: number, label?: string }} Pick
 * @typedef {{ faces: { body: number, vertices: number[], triangles: number[] }[], edges: { body: number, points: number[] }[] }} Topo
 * @typedef {{ dof: number, adr: number, hinge: boolean, a: THREE.Vector3, ax: THREE.Vector3, e1: THREE.Vector3, e2: THREE.Vector3, from: number, prev: number, q0: number, acc: number, target: number }} Pin
 */

const mj = await loadMujoco();
/** @type {MjModel | undefined} */ let model;
/** @type {MjData | undefined} */ let data;
/** @type {Topo} */ let topo = { faces: [], edges: [] };
let version = 0;
/** @type {(THREE.Mesh | null)[]} */ let objects = [];
/** @type {THREE.Mesh[]} */ let faceMeshes = [];
/** @type {THREE.LineSegments[]} */ let edgeLines = [];
/** @type {THREE.LineSegments[]} */ let edgeHi = [];
let dirty = true, until = 0;
/** @type {Pick[]} */ let selection = [];
/** @type {Pin | null} */ let pin = null;
/** @type {Map<number, string>} */ let labelOf = new Map();
/** @type {{ label: string, index: number }[]} */ let list = [];
/** @type {Set<string>} */ const hidden = new Set();
let showBodies = true;
let playing = false;
const playTip = /** @type {HTMLElement} */ (document.getElementById("play-tip"));
const playBtn = /** @type {HTMLButtonElement} */ (document.getElementById("play"));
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
const meshes = new THREE.Group();
scene.add(meshes);

// overlay groups are indexed by MuJoCo body id and follow the body pose, not the recentred geom.
const overlay = new THREE.Group();
scene.add(overlay);
/** @type {THREE.Group[]} */ let bodies = [];
const DARK = 0x222222, ORANGE = 0xff8800;
const edgeMat = new THREE.LineBasicMaterial({ color: 0x333333, transparent: true, opacity: 0.6, toneMapped: false });
const edgeSel = new THREE.LineBasicMaterial({ color: ORANGE, toneMapped: false });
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
  objects.forEach((o, i) => o && (o.material = ghost(model?.geom_bodyid[i]) ? ghostMat : bodyMat.get(model?.geom_bodyid[i] ?? 0) ?? material));
  for (const s of selection) {
    if (s.type === "face") faceMeshes[s.index].material = faceSel;
  }
  renderBodies();
  syncCaps();
  dirty = true;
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
function renderBodies() {
  bodiesBtn.disabled = list.length < 2;
  bodiesCard.classList.toggle("hidden", list.length < 2 || !showBodies);
  const head = document.createElement("div");
  head.className = "flex items-center justify-between mb-1 h-6";
  head.innerHTML = '<span class="text-xs font-semibold opacity-60">Bodies</span>';
  const all = document.createElement("button");
  all.className = "btn btn-ghost btn-xs" + (hidden.size ? "" : " invisible");
  all.textContent = "Show all";
  all.onclick = () => (hidden.clear(), refreshSelection());
  head.append(all);
  const rows = list.map(({ label, index }) => {
    const off = hidden.has(label), only = !off && hidden.size === list.length - 1;
    const r = document.createElement("div");
    r.className = "flex items-center gap-1 h-8 pl-2 rounded cursor-pointer" + (selection.some((s) => s.label === label) ? " bg-warning/60" : " hover:bg-base-200") + (off ? " opacity-50" : "");
    const t = document.createElement("span");
    t.className = "truncate flex-1";
    t.textContent = label;
    r.append(t,
      iconBtn(off ? ICONS.off : ICONS.eye, off ? "Show" : "Hide", false, () => (off ? hidden.delete(label) : hidden.add(label), refreshSelection())),
      iconBtn(ICONS.focus, only ? "Show all" : "Isolate", only, () => {
        hidden.clear();
        if (!only) list.forEach((b) => b.label !== label && hidden.add(b.label));
        refreshSelection();
      }));
    r.onclick = (e) => {
      const hit = { type: /** @type {const} */ ("body"), index, label };
      selection = e.shiftKey || e.metaKey ? (selection.some((s) => s.label === label) ? selection.filter((s) => s.label !== label) : [...selection, hit]) : [hit];
      refreshSelection();
    };
    return r;
  });
  bodiesCard.replaceChildren(head, ...rows);
}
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
  objects.forEach((o, i) => {
    const b = model?.geom_bodyid[i] ?? 0;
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
  for (const m of [material, ghostMat, edgeMat, edgeSel, edgeGhost, faceMat, faceSel, ...bodyMat.values()]) m.clippingPlanes = c;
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
    g.matrixWorldNeedsUpdate = true;
  });
  const xpos = data.geom_xpos, xmat = data.geom_xmat;
  objects.forEach((obj, i) => {
    if (!obj) return;
    const p = i * 3, r = i * 9;
    obj.matrix.set(
      xmat[r], xmat[r + 1], xmat[r + 2], xpos[p],
      xmat[r + 3], xmat[r + 4], xmat[r + 5], xpos[p + 1],
      xmat[r + 6], xmat[r + 7], xmat[r + 8], xpos[p + 2],
      0, 0, 0, 1,
    );
    obj.matrixWorldNeedsUpdate = true;
  });
}

/** @param {THREE.Object3D} group */
function clear(group) {
  group.traverse((o) => /** @type {THREE.Mesh} */ (o).geometry?.dispose());
  group.clear();
}

/** @param {number} b */
function bodyName(b) {
  const a = model?.name_bodyadr[b], n = model?.names;
  return new TextDecoder().decode(n.subarray(a, n.indexOf(0, a)));
}

/** @param {MjModel} m */
const layout = (m) => [m.nbody, m.njnt, m.neq, ...m.jnt_type, ...m.jnt_bodyid, ...m.jnt_axis, ...m.jnt_pos].join();

let reframe = false;
addEventListener("mjcad:project", () => (reframe = true));

/** @param {boolean} first */
async function load(first) {
  const spinner = document.getElementById("loading");
  spinner?.classList.remove("hidden");
  try {
    await loadInner(first);
  } finally {
    spinner?.classList.add("hidden");
  }
}

/** @param {boolean} first */
async function loadInner(first) {
  const [mjb, t] = await Promise.all([
    fetchRetry("model.mjb", (r) => r.arrayBuffer()),
    fetchRetry("topology.json", (r) => r.json()),
  ]);
  topo = t;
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
  playTip.classList.toggle("hidden", model.nu === 0);
  if (kept?.key === layout(model)) {
    data.qpos.set(kept.qpos);
    data.qvel.set(kept.qvel);
  }
  mj.mj_kinematics(model, data);
  clear(meshes);
  clear(overlay);
  bodies = Array.from({ length: model.nbody }, () => {
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    overlay.add(g);
    return g;
  });
  objects = [];
  for (let i = 0; i < model.ngeom; i++) {
    if (model.geom_type[i] !== MESH || model.geom_group[i] === 3) {
      objects.push(null);
      continue;
    }
    const id = model.geom_dataid[i];
    const v = model.mesh_vertadr[id], f = model.mesh_faceadr[id];
    const pos = [];
    for (let k = f * 3; k < (f + model.mesh_facenum[id]) * 3; k++) {
      const a = (v + model.mesh_face[k]) * 3;
      pos.push(model.mesh_vert[a], model.mesh_vert[a + 1], model.mesh_vert[a + 2]);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geometry.computeVertexNormals();
    const mesh = new THREE.Mesh(geometry, material);
    mesh.matrixAutoUpdate = false;
    objects.push(mesh);
    meshes.add(mesh);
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
  labelOf = new Map();
  objects.forEach((o, i) => {
    const b = model?.geom_bodyid[i];
    if (o && b && !labelOf.has(b)) labelOf.set(b, bodyName(b));
  });
  const order = [...new Set(topo.faces.map((f) => f.body))];
  list = [...labelOf].map(([id, label]) => ({ label, index: order.indexOf(id) })).sort((a, b) => a.index - b.index);
  const known = new Set(list.map((b) => b.label));
  for (const h of hidden) if (list.length < 2 || !known.has(h)) hidden.delete(h);
  bodyMat.forEach((m) => m.dispose());
  bodyMat = new Map(list.length ? [...labelOf].map(([id, label]) => {
    const hw = label.startsWith("hw_");
    return [id, new THREE.MeshStandardMaterial({ color: hw ? 0xaab2ba : PALETTE[order.indexOf(id) % PALETTE.length],
      roughness: hw ? 0.35 : 0.6, metalness: hw ? 0.8 : 0, ...matOpts })];
  }) : []);
  objects.forEach((o, i) => o && (o.material = bodyMat.get(model?.geom_bodyid[i] ?? 0) ?? material));
  selection = [];
  refreshSelection();
  update();
  const box = new THREE.Box3();
  for (const obj of objects) if (obj) { obj.updateMatrixWorld(); box.expandByObject(obj); }
  modelBox = box;
  secBtn.disabled = box.isEmpty();
  if (box.isEmpty()) section = null;
  applySection();
  if (box.isEmpty()) {
    reframe = true;
    return;
  }
  if (!first && !reframe) return;
  reframe = false;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(size, -size, size * 0.7).multiplyScalar(3));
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
  dirty = true;
}
new ResizeObserver(resize).observe(canvas);
resize();

/** @param {boolean} on */
function setPlay(on) {
  playing = on && !!model?.nu;
  if (data && model) {
    for (let i = 0; i < model.nu; i++) data.ctrl[i] = playing ? model.actuator_user[i * model.nuser_actuator] : 0;
    if (!playing) data.qvel.fill(0);
  }
  document.getElementById("play-icon")?.classList.toggle("hidden", playing);
  document.getElementById("pause-icon")?.classList.toggle("hidden", !playing);
  dirty = true;
}
addEventListener("mjcad:project", () => setPlay(false));
playBtn.onclick = () => (setPlay(!playing), playBtn.blur());
addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement || e.target instanceof HTMLButtonElement || !model?.nu) return;
  e.preventDefault();
  setPlay(!playing);
});

function step() {
  if (!model || !data || (!pin && !playing && performance.now() > until)) return false;
  const dt = model.opt.timestep, n = Math.max(1, Math.round(1 / 60 / dt));
  const dq = pin ? (pin.target - data.qpos[pin.adr]) / n : 0;
  for (let i = 0; i < n; i++) {
    if (pin) data.qvel[pin.dof] = dq / dt;
    mj.mj_step(model, data);
  }
  mj.mj_kinematics(model, data);
  return true;
}

controls.addEventListener("change", () => (dirty = true));
renderer.setAnimationLoop(() => {
  const moved = step();
  if (moved) update();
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
    const p = { dof: model.jnt_dofadr[j], adr, hinge: t === HINGE, a, ax, e1, e2: ax.clone().cross(e1), from: 0, prev: 0, q0, acc: 0, target: q0 };
    const v = jointValue(p, e);
    if (v === null) return null;
    p.from = p.prev = v;
    return p;
  }
  return null;
}
canvas.addEventListener("pointerdown", (e) => {
  down = [e.clientX, e.clientY];
  boxing = e.shiftKey;
  pin = boxing ? null : startPin(e);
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
    refreshSelection();
  }
  if (drag) return;
  setRay(e);
  raycaster.params.Line.threshold = camera.position.distanceTo(controls.target) * 0.01;
  overlay.updateMatrixWorld(true);
  const face = pick(raycaster.intersectObjects(live(faceMeshes, topo.faces)));
  const edge = pick(raycaster.intersectObjects(edgeLines.filter((l) => !ghost(l.userData.body))));
  /** @type {Pick | null} */
  let hit = null;
  if (edge && (!face || edge.distance <= face.distance + raycaster.params.Line.threshold))
    hit = { type: "edge", index: edge.object.userData.ids[(edge.index ?? 0) / 2] };
  else if (face) hit = { type: "face", index: faceMeshes.indexOf(/** @type {THREE.Mesh} */ (face.object)) };
  /** @param {Pick} s */
  const same = (s) => hit && s.type === hit.type && s.index === hit.index;
  if (e.shiftKey) {
    if (hit) selection = selection.some(same) ? selection.filter((s) => !same(s)) : [...selection, hit];
  } else selection = hit ? [hit] : [];
  refreshSelection();
});
