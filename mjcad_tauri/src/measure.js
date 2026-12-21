import * as THREE from "three";

const PAR = Math.cos(Math.PI / 180);

/** Perpendicular segment between two parallel axes (unit directions, within 1 degree), or null.
 * @param {THREE.Vector3} ca @param {THREE.Vector3} a @param {THREE.Vector3} cb @param {THREE.Vector3} b @returns {[THREE.Vector3, THREE.Vector3] | null} */
export function axisGap(ca, a, cb, b) {
  if (Math.abs(a.dot(b)) < PAR) return null;
  const d = cb.clone().sub(ca);
  return [ca.clone(), ca.clone().add(d.addScaledVector(a, -d.dot(a)))];
}

/** Segment from point pa to its projection on plane B, for two parallel planes (unit normals), or null.
 * @param {THREE.Vector3} pa @param {THREE.Vector3} na @param {THREE.Vector3} pb @param {THREE.Vector3} nb @returns {[THREE.Vector3, THREE.Vector3] | null} */
export function planeGap(pa, na, pb, nb) {
  if (Math.abs(na.dot(nb)) < PAR) return null;
  return [pa.clone(), pa.clone().addScaledVector(na, pb.clone().sub(pa).dot(na))];
}

/** Segment from the foot of point q on the line (p, unit d) to q.
 * @param {THREE.Vector3} q @param {THREE.Vector3} p @param {THREE.Vector3} d @returns {[THREE.Vector3, THREE.Vector3]} */
export function pointLine(q, p, d) {
  return [p.clone().addScaledVector(d, q.clone().sub(p).dot(d)), q.clone()];
}

/** Segment from point q along the normal to the plane (p, unit n).
 * @param {THREE.Vector3} q @param {THREE.Vector3} p @param {THREE.Vector3} n @returns {[THREE.Vector3, THREE.Vector3]} */
export function pointPlane(q, p, n) {
  return [q.clone(), q.clone().addScaledVector(n, p.clone().sub(q).dot(n))];
}

const EPS = 5e-5;
/** @typedef {[number, number]} P2 */
/** @typedef {{ lo: P2, hi: P2 }} Rect */
/** @typedef {{ c: P2, r: number }} Hole */
/** @typedef {{ val: number, what: string, p?: P2, q?: P2, hole?: Hole }} Dim2 */

/** Bounding rectangle of flat 2D points [u, v, u, v, ...].
 * @param {number[]} f @returns {Rect} */
export function rectOf(f) {
  const u = f.filter((_, i) => i % 2 === 0), v = f.filter((_, i) => i % 2 === 1);
  return { lo: [Math.min(...u), Math.min(...v)], hi: [Math.max(...u), Math.max(...v)] };
}

/** The cutout or hole nearest to point p (within tol), or undefined.
 * @param {P2} p @param {Hole[]} holes @param {Rect[]} rects @param {number} tol @returns {Hole | Rect | undefined} */
export function pickFeature(p, holes, rects, tol) {
  /** @type {Hole | Rect | undefined} */ let best;
  let bd = tol;
  const test = (/** @type {Hole | Rect} */ f, /** @type {number} */ d) => { if (d < bd) (best = f, bd = d); };
  holes.forEach((h) => test(h, Math.max(Math.hypot(p[0] - h.c[0], p[1] - h.c[1]) - h.r, 0)));
  rects.forEach((r) => test(r, Math.hypot(Math.max(r.lo[0] - p[0], 0, p[0] - r.hi[0]), Math.max(r.lo[1] - p[1], 0, p[1] - r.hi[1]))));
  return best;
}

/** Real dimensions of one feature in the face's (u, v) frame. rects are the non-circle cutouts only, so a hole never measures to itself.
 * Cutout: width, length, nearest plate edge per axis, nearest neighbour gap per axis. Hole: diameter, nearest plate edge per axis, nearest cutout, next hole in its row and column (or the nearest hole).
 * @param {Hole | Rect} f @param {Rect[]} rects @param {[P2, P2]} R face range per axis @param {Hole[]} [holes] all holes on the face @returns {Dim2[]} */
export function featureDims(f, rects, R, holes = []) {
  /** @type {Dim2[]} */ const out = [];
  const seg = (/** @type {number} */ i, /** @type {number} */ a, /** @type {number} */ b, /** @type {number} */ o) => /** @type {{ p: P2, q: P2 }} */ (i ? { p: [o, a], q: [o, b] } : { p: [a, o], q: [b, o] });
  if ("c" in f) {
    out.push({ hole: f, val: 2 * f.r, what: "hole Ø" });
    R.forEach(([lo, hi], i) => {
      const a = f.c[i] - lo < hi - f.c[i] ? lo : hi;
      out.push({ ...seg(i, f.c[i], a, f.c[1 - i]), val: Math.abs(a - f.c[i]), what: `hole centre to plate edge (${"uv"[i]})` });
    });
    /** @type {Dim2 | undefined} */ let best;
    for (const r of rects) {
      const q = /** @type {P2} */ ([0, 1].map((i) => Math.min(Math.max(f.c[i], r.lo[i]), r.hi[i])));
      const d = Math.hypot(q[0] - f.c[0], q[1] - f.c[1]);
      if (!best || d < best.val) best = { p: f.c, q, val: d, what: "hole centre to nearest slot" };
    }
    if (best) out.push(best);
    const others = holes.filter((h) => h !== f && Math.hypot(h.c[0] - f.c[0], h.c[1] - f.c[1]) > EPS);
    let lined = false;
    [0, 1].forEach((i) => {
      const row = others.filter((h) => Math.abs(h.c[1 - i] - f.c[1 - i]) < 5e-4).sort((a, b) => Math.abs(a.c[i] - f.c[i]) - Math.abs(b.c[i] - f.c[i]))[0];
      if (row) (lined = true), out.push({ p: f.c, q: row.c, val: Math.abs(row.c[i] - f.c[i]), what: `hole to next hole (${"uv"[i]})` });
    });
    const near = others.sort((a, b) => Math.hypot(a.c[0] - f.c[0], a.c[1] - f.c[1]) - Math.hypot(b.c[0] - f.c[0], b.c[1] - f.c[1]))[0];
    if (!lined && near) out.push({ p: f.c, q: near.c, val: Math.hypot(near.c[0] - f.c[0], near.c[1] - f.c[1]), what: "hole to nearest hole" });
    return out;
  }
  R.forEach(([lo, hi], i) => {
    const o = 1 - i, at = (/** @type {number} */ t) => f.lo[o] + t * (f.hi[o] - f.lo[o]);
    out.push({ ...seg(i, f.lo[i], f.hi[i], at(0.5)), val: f.hi[i] - f.lo[i], what: `slot size along ${"uv"[i]}` });
    const [a, b] = f.lo[i] - lo < hi - f.hi[i] ? [lo, f.lo[i]] : [f.hi[i], hi];
    out.push({ ...seg(i, a, b, at(0.25)), val: b - a, what: `slot to plate edge (${"uv"[i]})` });
    /** @type {Dim2 | undefined} */ let g;
    for (const r of rects) {
      const l = Math.max(f.lo[o], r.lo[o]), h = Math.min(f.hi[o], r.hi[o]);
      if (r === f || h - l <= EPS) continue;
      for (const [x, y] of [[f.hi[i], r.lo[i]], [r.hi[i], f.lo[i]]]) if (y - x > EPS && (!g || y - x < g.val)) g = { ...seg(i, x, y, l + 0.75 * (h - l)), val: y - x, what: `gap to next slot (${"uv"[i]})` };
    }
    if (g) out.push(g);
  });
  return out;
}

/** True when the unit direction d is parallel to the plane with unit normal n (within 1 degree).
 * @param {THREE.Vector3} d @param {THREE.Vector3} n */
export const flat = (d, n) => Math.abs(d.dot(n)) < Math.sin(Math.PI / 180);

/** Evenly spaced target per value: dense rank (values within 1 mm share one) mapped to mid +- span / 2.
 * @param {number[]} v @param {number} mid @param {number} span */
export function spread(v, mid, span) {
  const u = [...new Set(v)].sort((a, b) => a - b), rank = new Map();
  u.forEach((x, i) => rank.set(x, i && x - u[i - 1] < 1e-3 ? rank.get(u[i - 1]) : (rank.get(u[i - 1]) ?? -1) + 1));
  const n = Math.max(...rank.values());
  return v.map((x) => (n ? mid + (rank.get(x) / n - 0.5) * span : mid));
}

if (/** @type {any} */ (globalThis).process?.argv[1]?.endsWith("measure.js")) {
  const { default: assert } = await import(/** @type {string} */ ("node:assert/strict"));
  const V = (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => new THREE.Vector3(x, y, z);
  const near = (/** @type {THREE.Vector3} */ a, /** @type {THREE.Vector3} */ b) => assert.ok(a.distanceTo(b) < 1e-9, `${a.toArray()} != ${b.toArray()}`);
  let [a, b] = /** @type {[THREE.Vector3, THREE.Vector3]} */ (axisGap(V(0, 0, 0), V(1, 0, 0), V(5, 3, 0), V(1, 0, 0)));
  near(a, V(0, 0, 0)); near(b, V(0, 3, 0));
  assert.equal(axisGap(V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 1, 0)), null);
  [a, b] = /** @type {[THREE.Vector3, THREE.Vector3]} */ (planeGap(V(1, 2, 3), V(0, 0, 1), V(0, 0, 7), V(0, 0, 1)));
  near(a, V(1, 2, 3)); near(b, V(1, 2, 7));
  assert.equal(planeGap(V(0, 0, 0), V(0, 0, 1), V(0, 0, 7), V(1, 0, 0)), null);
  [a, b] = pointLine(V(4, 3, 0), V(0, 0, 0), V(1, 0, 0));
  near(a, V(4, 0, 0)); near(b, V(4, 3, 0));
  [a, b] = pointLine(V(2, 2, 0), V(0, 0, 0), V(1, 1, 0).normalize());
  near(a, V(2, 2, 0)); assert.ok(a.distanceTo(b) < 1e-9);
  [a, b] = pointPlane(V(1, 2, 3), V(9, 9, 7), V(0, 0, 1));
  near(a, V(1, 2, 3)); near(b, V(1, 2, 7));
  assert.ok(flat(V(1, 0, 0), V(0, 0, 1)) && !flat(V(0, 0, 1), V(0, 0, 1)));
  const nr = (/** @type {number} */ a, /** @type {number} */ b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);
  nr(rectOf([1, 2, 5, 2, 5, 9, 1, 9]).hi[1], 9);
  // plate 100 x 60, 3 slots 4 x 20 with 6 mm bars, one hole r=1.7 mm
  const R = /** @type {[P2, P2]} */ ([[0, 0.1], [0, 0.06]]);
  const rs = [30, 40, 50].map((x) => /** @type {Rect} */ ({ lo: [x / 1000, 0.02], hi: [(x + 4) / 1000, 0.04] }));
  const s = featureDims(rs[1], rs, R);
  assert.equal(s.length, 5);
  [0.004, 0.04, 0.006, 0.02, 0.02].forEach((v, j) => nr(s[j].val, v));
  // edge slot has a neighbour on one side only: bar 6 mm
  nr(/** @type {number} */ (featureDims(rs[0], rs, R).find((d) => d.p?.[1] === d.q?.[1] && Math.abs(d.val - 0.006) < 1e-9)?.val), 0.006);
  // block gap: the nearest neighbour sits in another block, 30 mm away
  const far = /** @type {Rect} */ ({ lo: [0.084, 0.02], hi: [0.088, 0.04] });
  assert.ok(featureDims(rs[2], [rs[2], far], R).some((d) => Math.abs(d.val - 0.03) < 1e-9));
  // hole: diameter, 2 plate edges, nearest cutout; never itself
  const h = { c: /** @type {P2} */ ([0.01, 0.05]), r: 0.0017 };
  const hd = featureDims(h, rs, R);
  assert.equal(hd.length, 4); nr(hd[0].val, 0.0034); nr(hd[1].val, 0.01); nr(hd[2].val, 0.01);
  nr(hd[3].val, Math.hypot(0.02, 0.01));
  assert.equal(featureDims(h, [], R).length, 3);
  const h2 = { c: /** @type {P2} */ ([h.c[0] + 0.032, h.c[1]]), r: h.r }, h3 = { c: /** @type {P2} */ ([h.c[0] + 0.01, h.c[1] + 0.02]), r: h.r };
  assert.ok(featureDims(h, [], R, [h, h2]).some((d) => d.what === "hole to next hole (u)" && Math.abs(d.val - 0.032) < 1e-9));
  assert.ok(featureDims(h, [], R, [h, h3]).some((d) => d.what === "hole to nearest hole" && Math.abs(d.val - Math.hypot(0.01, 0.02)) < 1e-9));
  assert.ok(!featureDims(h, [], R).some((d) => Math.abs(d.val - 0.0017) < 1e-9));
  // hover hit test: inside a slot, near a hole rim, plain area
  assert.equal(pickFeature([0.032, 0.03], [h], rs, 0.002), rs[0]);
  assert.equal(pickFeature([0.0115, 0.05], [h], rs, 0.002), h);
  assert.equal(pickFeature([0.07, 0.01], [h], rs, 0.002), undefined);
  // stacked shelves 20 mm apart near the middle separate; equal coordinates stay together
  const sp = spread([0, 0.5, 0.51, 0.5005, 1], 0.5, 1);
  nr(sp[0], 0); nr(sp[4], 1); nr(sp[1], 1 / 3);
  assert.ok(sp[2] - sp[1] > 0.1 && sp[3] === sp[1] && spread([3, 3], 3, 1)[0] === 3);
  console.log("measure ok");
}
