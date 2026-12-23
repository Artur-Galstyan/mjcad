import { $, el } from "./dom.js";

/** @typedef {import("./chat.js").Node} Node */
/** @typedef {import("./chat.js").Run} Run */

const COLORS = [["stroke-primary", "fill-primary"], ["stroke-secondary", "fill-secondary"], ["stroke-accent", "fill-accent"], ["stroke-info", "fill-info"], ["stroke-success", "fill-success"], ["stroke-warning", "fill-warning"]];
const timeline = $("timeline");
const tip = el("fixed hidden z-50 max-w-sm w-max rounded-box bg-base-100 shadow-xl p-3 text-sm text-left whitespace-pre-wrap line-clamp-6 pointer-events-none");
document.body.append(tip);
timeline.addEventListener("mouseleave", () => tip.classList.add("hidden"));
timeline.addEventListener("mouseover", (e) => {
  const r = /** @type {HTMLElement} */ (e.target).closest("[data-tip]");
  if (!(r instanceof HTMLElement)) return;
  const b = r.getBoundingClientRect();
  tip.textContent = r.dataset.tip ?? "";
  Object.assign(tip.style, { left: b.right + 8 + "px", top: b.top + "px" });
  tip.classList.remove("hidden");
});

/**
 * @param {{ nodes: Node[], root: number, current: number, switching: number | null, runs: Run[] }} data
 * @param {(id: number) => void} onPick
 */
export function drawTimeline({ nodes, root, current, switching, runs }, onPick) {
  const kids = nodes.map(() => /** @type {number[]} */ ([]));
  nodes.forEach((n) => n.parent !== null && kids[n.parent].push(n.id));
  /** @type {number[]} */ const order = [];
  /** @type {number[]} */ const row = [];
  /** @type {number[]} */ const lane = [];
  /** @param {number} id */
  const walk = (id) => {
    row[id] = order.push(id) - 1;
    kids[id].forEach(walk);
  };
  /** @param {number} id @returns {number} */
  const end = (id) => (kids[id].length ? end(kids[id][0]) : row[id]);
  /** @type {[number, number][][]} */ const used = [];
  /** @param {number} s @param {number} e */
  const take = (s, e) => {
    let l = 0;
    while (used[l]?.some(([a, b]) => a <= e && s <= b)) l++;
    (used[l] ??= []).push([s, e]);
    return l;
  };
  if (nodes.length) walk(root);
  for (const id of order) {
    const p = nodes[id].parent;
    lane[id] = p === null ? take(0, end(id)) : kids[p][0] === id ? lane[p] : take(row[p], end(id));
  }
  const x = (/** @type {number} */ id) => 8 + lane[id] * 14, y = (/** @type {number} */ id) => row[id] * 28 + 14;
  const col = (/** @type {number} */ id) => COLORS[lane[id] % COLORS.length];
  let svg = "";
  for (const id of order) {
    const p = nodes[id].parent;
    if (p === null) continue;
    const d = lane[p] === lane[id] ? `M${x(id)} ${y(id)}V${y(p)}` : `M${x(p)} ${y(p)}H${x(id)}V${y(id)}`;
    svg += `<path d="${d}" class="${col(id)[0]}" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
  }
  for (const id of order) {
    const cls = col(id)[1] + (id === switching || runs.some((r) => r.base === id) ? " animate-pulse" : "");
    if (id === current) svg += `<circle cx="${x(id)}" cy="${y(id)}" r="7" class="${col(id)[0]}" fill="none" stroke-width="2"/>`;
    svg += `<circle cx="${x(id)}" cy="${y(id)}" r="4" class="${cls}"/>`;
  }
  const graph = el("relative");
  graph.innerHTML = `<svg class="absolute left-0 top-0 pointer-events-none overflow-visible" width="${used.length * 14 + 8}" height="${order.length * 28}">${svg}</svg>`;
  for (const id of order) {
    const r = el("h-7 flex items-center rounded cursor-pointer hover:bg-base-200 " + (id === current ? "font-bold" : ""));
    r.style.paddingLeft = used.length * 14 + 12 + "px";
    r.dataset.tip = nodes[id].prompt;
    r.append(el("truncate", nodes[id].prompt));
    r.onclick = () => onPick(id);
    graph.append(r);
  }
  timeline.replaceChildren(graph);
}
