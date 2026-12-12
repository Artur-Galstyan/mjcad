import { marked } from "marked";
import DOMPurify from "dompurify";
import { save } from "@tauri-apps/plugin-dialog";

import { API, fetchRetry } from "./api.js";

/** @typedef {{ id: number, parent: number | null, prompt: string, reply: string, images: string[] }} Node */
/** @typedef {{ root: number, base: number, prompt: string, status: string }} Run */

/** @param {string} id */
const $ = (id) => {
  const e = document.getElementById(id);
  if (!e) throw new Error("missing #" + id);
  return e;
};
const [panel, dot, toggle, arrow, stopIcon, histBtn, timeline, menu, projects] = ["panel", "dot", "toggle", "arrow", "stop-icon", "history", "timeline", "menu", "projects"].map($);
const input = /** @type {HTMLTextAreaElement} */ ($("input"));
const thumbs = $("thumbs");
const send = /** @type {HTMLButtonElement} */ ($("send"));

/** @type {string[]} */ const imgs = [];

/** @param {string[]} srcs @param {(i: number) => void} [remove] */
function strip(srcs, remove) {
  const row = el("flex gap-2");
  srcs.forEach((src, i) => {
    const w = el("relative");
    w.append(Object.assign(new Image(), { src, className: "h-10 rounded-lg" }));
    if (remove) {
      const x = Object.assign(document.createElement("button"), { className: "btn btn-circle btn-neutral btn-xs size-4 min-h-0 p-0 absolute -top-1 -right-1", textContent: "✕", ariaLabel: "Remove" });
      x.onclick = () => remove(i);
      w.append(x);
    }
    row.append(w);
  });
  return row;
}

function renderThumbs() {
  thumbs.replaceChildren(strip(imgs, (i) => (imgs.splice(i, 1), renderThumbs())));
  thumbs.classList.toggle("hidden", !imgs.length);
}

/** @param {Iterable<File>} files */
async function attach(files) {
  for (const f of files) {
    const b = await createImageBitmap(f).catch(() => null);
    if (!b) continue;
    const k = Math.min(1, 1568 / Math.max(b.width, b.height));
    const c = Object.assign(document.createElement("canvas"), { width: Math.round(b.width * k), height: Math.round(b.height * k) });
    c.getContext("2d")?.drawImage(b, 0, 0, c.width, c.height);
    imgs.push(f.size < 300000 ? c.toDataURL("image/png") : c.toDataURL("image/jpeg", 0.9));
  }
  imgs.splice(5);
  renderThumbs();
}

/** @param {DataTransfer | null} d */
const imageFiles = (d) => [...(d?.files ?? [])].filter((f) => f.type.startsWith("image/"));

/** @param {boolean} open */
function setOpen(open) {
  panel.classList.toggle("hidden", !open);
  if (open) {
    dot.classList.add("hidden");
    panel.scrollTop = panel.scrollHeight;
  }
}

/** @type {Node[]} */ let nodes = [];
let current = 0, showTimeline = true;
/** @type {Run[]} */ let runs = [];
/** @type {string | null} */ let pending = null;
/** @type {number | null} */ let switching = null;
const COLORS = [["stroke-primary", "fill-primary"], ["stroke-secondary", "fill-secondary"], ["stroke-accent", "fill-accent"], ["stroke-info", "fill-info"], ["stroke-success", "fill-success"], ["stroke-warning", "fill-warning"]];
timeline.addEventListener("mouseleave", () => tip.classList.add("hidden"));
/** @type {string | null} */ let error = null;
let status = "", note = "";
/** @type {Set<number>} */ const submitting = new Set();

/** @param {string} cls @param {string} [text] */
const el = (cls, text) => Object.assign(document.createElement("div"), { className: cls, textContent: text ?? "" });

const tip = el("tooltip tooltip-right tooltip-open fixed hidden w-0 pointer-events-none z-50");
document.body.append(tip);
timeline.addEventListener("mouseover", (e) => {
  const r = /** @type {HTMLElement} */ (e.target).closest("[data-tip]");
  if (!(r instanceof HTMLElement)) return;
  const b = r.getBoundingClientRect();
  tip.dataset.tip = r.dataset.tip;
  Object.assign(tip.style, { left: b.right + "px", top: b.top + "px", height: b.height + "px" });
  tip.classList.remove("hidden");
});
async function refresh() {
  const l = await fetchRetry("lineage", (r) => r.json());
  nodes = l.nodes;
  current = l.current;
  switching = null;
  runs = l.runs;
  const root = rootOf(current), r = runs.find((x) => x.root === root);
  if (r || !submitting.has(root)) {
    pending = r?.prompt ?? null;
    status = r?.status ?? "";
    input.placeholder = pending === null ? "Describe a change…" : status || "Working…";
    lock(pending !== null);
  }
  render();
}

/** @param {boolean} on */
function lock(on) {
  input.disabled = on;
  arrow.classList.toggle("hidden", on);
  stopIcon.classList.toggle("hidden", !on);
}

/** @param {number} id */
function rootOf(id) {
  let n = nodes[id];
  while (n?.parent != null) n = nodes[n.parent];
  return n?.id ?? 0;
}

/** @param {string} path @param {string} body @param {number} id @param {boolean} [project] */
async function go(path, body, id, project = false) {
  if (switching !== null) return;
  switching = id;
  render();
  $("loading").classList.remove("hidden");
  if (project) dispatchEvent(new Event("mjcad:project"));
  await fetch(API + path, { method: "POST", body }).catch(() => {
    switching = null;
    $("loading").classList.add("hidden");
    render();
  });
}

async function exportModel() {
  if (switching !== null) return;
  const path = await save({ defaultPath: "model.3mf", filters: [{ name: "3MF", extensions: ["3mf"] }, { name: "STEP", extensions: ["step"] }, { name: "STL", extensions: ["stl"] }] });
  if (!path) return;
  try {
    const r = await fetch(API + "export", { method: "POST", body: path });
    error = r.ok ? null : await r.text();
  } catch (err) {
    error = err instanceof Error ? err.message : String(err);
  }
  if (error) setOpen(true);
  render();
}

function renderProjects() {
  const cur = rootOf(current);
  projects.replaceChildren(...nodes.filter((n) => n.parent === null).map((r) => {
    let last = r.id;
    nodes.forEach((n) => rootOf(n.id) === r.id && (last = n.id));
    const b = document.createElement("button");
    b.className = "flex w-full min-w-0" + (r.id === cur ? " font-semibold" : "");
    b.append(el("truncate", nodes.find((n) => n.parent === r.id)?.prompt ?? "Empty project"));
    const busy = runs.some((x) => x.root === r.id);
    if (busy) b.append(el("loading loading-spinner loading-xs ml-auto"));
    if (r.id === cur) b.append(el(busy ? "ml-2" : "ml-auto", "✓"));
    b.onclick = () => go("checkout", String(last), last, true);
    const li = document.createElement("li");
    li.append(b);
    return li;
  }));
}

function syncTimeline() {
  const has = nodes.some((n) => n.parent === rootOf(current));
  /** @type {HTMLButtonElement} */ (histBtn).disabled = !has;
  timeline.classList.toggle("hidden", !has || !showTimeline);
}

function render() {
  syncTimeline();
  renderProjects();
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
  if (nodes.length) walk(rootOf(current));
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
    r.onclick = () => go("checkout", String(id), id);
    graph.append(r);
  }
  timeline.replaceChildren(graph);

  const path = [];
  for (let n = nodes[current]; n; n = nodes[n.parent ?? -1]) path.unshift(n);
  panel.replaceChildren();
  for (const n of path.slice(1)) {
    const a = el("prose prose-sm max-w-none");
    a.innerHTML = DOMPurify.sanitize(marked.parse(n.reply, { async: false }));
    panel.append(el("text-sm opacity-60", n.prompt || "(image)"));
    if (n.images.length) panel.append(strip(n.images));
    panel.append(a);
  }
  if (pending !== null) panel.append(el("text-sm opacity-60", pending || "(image)"), el("loading loading-dots"), el("text-xs opacity-60 truncate", status));
  if (note) panel.append(el("text-sm opacity-60", note));
  if (error) panel.append(el("text-sm text-error", error));
  panel.scrollTop = panel.scrollHeight;
}

const grow = () => {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
};

const stop = () => pending !== null && fetch(API + "stop", { method: "POST", body: String(rootOf(current)) }).catch(() => {});

async function submit() {
  const text = input.value.trim();
  if ((!text && !imgs.length) || input.disabled) return;
  const body = JSON.stringify({ prompt: text, images: imgs });
  imgs.length = 0;
  renderThumbs();
  input.value = "";
  grow();
  lock(true);
  const root = rootOf(current);
  submitting.add(root);
  pending = text;
  error = null;
  note = "";
  status = "";
  render();
  try {
    const r = await fetch(API + "chat", { method: "POST", body });
    const { reply } = await r.json();
    if (!r.ok) throw new Error(reply);
    if (reply === "Stopped." && rootOf(current) === root) note = reply;
  } catch (err) {
    if (rootOf(current) === root) error = err instanceof Error ? err.message : String(err);
  }
  submitting.delete(root);
  await refresh();
  if (panel.classList.contains("hidden")) dot.classList.remove("hidden");
  input.focus();
}

histBtn.addEventListener("click", () => {
  showTimeline = !showTimeline;
  syncTimeline();
});
addEventListener("mjcad:version", refresh);
addEventListener("mjcad:status", refresh);
refresh();
input.addEventListener("input", grow);
input.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
  e.preventDefault();
  submit();
});
send.addEventListener("click", () => (pending === null ? submit() : stop()));
input.addEventListener("paste", (e) => {
  const f = imageFiles(e.clipboardData);
  if (!f.length) return;
  e.preventDefault();
  attach(f);
});
const bar = /** @type {HTMLElement} */ (input.parentElement);
bar.addEventListener("dragover", (e) => e.preventDefault());
bar.addEventListener("drop", (e) => {
  e.preventDefault();
  attach(imageFiles(e.dataTransfer));
});
toggle.addEventListener("click", () => setOpen(panel.classList.contains("hidden")));
addEventListener("keydown", (e) => e.key === "Escape" && (pending === null ? setOpen(false) : stop()));
const newProject = () => go("new", "", -1, true);
$("new").addEventListener("click", newProject);
$("export").addEventListener("click", exportModel);
menu.addEventListener("click", () => /** @type {HTMLElement} */ (document.activeElement).blur());
addEventListener("keydown", (e) => {
  if (!e.metaKey && !e.ctrlKey) return;
  const act = { n: newProject, s: exportModel }[/** @type {"n" | "s"} */ (e.key)];
  if (!act) return;
  e.preventDefault();
  act();
});
