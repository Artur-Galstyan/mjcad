import { marked } from "marked";
import DOMPurify from "dompurify";
import { save } from "@tauri-apps/plugin-dialog";

import { API, fetchRetry, pill } from "./api.js";
import { attachVim } from "./vim.js";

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
/** @type {Map<number, { text: string, images: string[] }[]>} */ const queues = new Map();
const queue = $("queue"), agent = $("agent"), agentText = $("agent-text");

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
  }
  const next = !r && !submitting.has(root) && queues.get(root)?.shift();
  render();
  if (next) run(next.text, next.images);
}

/** @param {boolean} on */
function lock(on) {
  agent.classList.toggle("hidden", !on);
  agentText.textContent = status || "Working…";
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
  pill("open", project ? "Opening project…" : "Loading");
  if (project) dispatchEvent(new Event("mjcad:project"));
  await fetch(API + path, { method: "POST", body }).catch(() => {
    switching = null;
    pill("open", null);
    render();
  });
}

async function exportModel() {
  if (switching !== null) return;
  const path = await save({ defaultPath: "model.3mf", filters: [{ name: "3MF", extensions: ["3mf"] }, { name: "STEP", extensions: ["step"] }, { name: "STL", extensions: ["stl"] }] });
  if (!path) return;
  pill("export", "Exporting…");
  try {
    const r = await fetch(API + "export", { method: "POST", body: path });
    error = r.ok ? null : await r.text();
  } catch (err) {
    error = err instanceof Error ? err.message : String(err);
  }
  pill("export", error ? null : "Exported");
  if (!error) setTimeout(() => pill("export", null), 1500);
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

function renderQueue() {
  const q = queues.get(rootOf(current)) ?? [];
  queue.replaceChildren(...q.map((p, i) => {
    const row = el("flex items-center gap-2 opacity-70");
    const x = Object.assign(document.createElement("button"), { className: "btn btn-ghost btn-circle btn-xs", textContent: "✕", ariaLabel: "Remove" });
    x.onclick = () => (q.splice(i, 1), renderQueue());
    row.append(el("truncate", p.text || "(image)"), x);
    return row;
  }));
  queue.classList.toggle("hidden", !q.length);
}

function syncTimeline() {
  const has = nodes.some((n) => n.parent === rootOf(current));
  /** @type {HTMLButtonElement} */ (histBtn).disabled = !has;
  timeline.classList.toggle("hidden", !has || !showTimeline);
}

function render() {
  syncTimeline();
  renderProjects();
  renderQueue();
  lock(pending !== null);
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

const stop = () => {
  queues.delete(rootOf(current));
  renderQueue();
  return pending !== null && fetch(API + "stop", { method: "POST", body: String(rootOf(current)) }).catch(() => {});
};

function submit() {
  const text = input.value.trim(), images = [...imgs];
  if (!text && !images.length) return;
  imgs.length = 0;
  renderThumbs();
  input.value = "";
  grow();
  if (pending === null) return run(text, images);
  const root = rootOf(current);
  queues.set(root, [...(queues.get(root) ?? []), { text, images }]);
  renderQueue();
}

/** @param {string} text @param {string[]} images */
async function run(text, images) {
  const body = JSON.stringify({ prompt: text, images });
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
}

histBtn.addEventListener("click", () => {
  showTimeline = !showTimeline;
  syncTimeline();
});
addEventListener("mjcad:version", refresh);
let statusTimer = 0;
addEventListener("mjcad:status", () => {
  statusTimer ||= setTimeout(() => ((statusTimer = 0), refresh()), 1000);
});
refresh();
input.addEventListener("input", grow);
const vim = attachVim(input, $("vim-badge"), submit);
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
addEventListener("keydown", (e) => e.key === "Escape" && e.target !== input && setOpen(false));
addEventListener("keydown", (e) => {
  const t = e.target;
  if ((e.key !== "i" && e.key !== "/") || e.metaKey || e.ctrlKey || e.altKey || t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement) return;
  e.preventDefault();
  vim.insert();
  input.focus();
});
const keys = /** @type {HTMLDialogElement} */ ($("keys")), settings = /** @type {HTMLDialogElement} */ ($("settings"));
const vimToggle = /** @type {HTMLInputElement} */ ($("vim-toggle"));
const hwToggle = /** @type {HTMLInputElement} */ ($("hw-toggle"));
/** @type {[string, string[][]][]} */
const KEYS = [
  ["Global", [["⌘N", "New project"], ["⌘S", "Export"], ["i /", "Focus prompt"], ["?", "This cheatsheet"]]],
  ["Prompt", [["Enter", "Send (queues while the agent runs)"], ["Shift+Enter", "Newline"], ["Esc", "Normal mode"], ["Esc Esc", "Leave prompt"], ["h j k l", "Move"], ["w b e", "Word motions"], ["0 ^ $", "Line start / first char / end"], ["gg G", "First / last line"], ["i a I A o O", "Enter insert mode"], ["x dd D C cc dw cw", "Delete / change"], ["u", "Undo"], ["p", "Paste"], ["Enter", "Send (normal mode)"]]],
  ["Viewer", [["h l", "Orbit left / right"], ["j k", "Orbit down / up"], ["H J K L", "Pan"], ["+ -", "Zoom"], ["f", "Fit"], ["Esc", "Clear selection"], ["b", "Focus bodies list"], ["B", "Show / hide bodies list"], ["x", "Hide selected"], ["o", "Isolate selected"], ["s", "Section view"], ["Space", "Play / pause"], ["m", "Show / hide motor speeds"], ["Click", "Drill body, face, edge, vertex"], ["Shift+Click", "Multi-select"], ["Shift+Drag", "Box select"]]],
  ["Bodies list", [["j k", "Move"], ["Enter", "Select"], ["Shift+Enter", "Add to selection"], ["x", "Hide"], ["o", "Isolate"], ["za Space", "Collapse group"], ["Esc", "Back to viewer"]]],
];
$("keys-list").append(...KEYS.map(([g, rows]) => {
  const box = el("break-inside-avoid", "");
  box.append(el("font-semibold mb-1", g), ...rows.map(([k, d]) => {
    const r = el("flex items-center gap-2 py-0.5 text-sm"), c = el("flex gap-1 shrink-0");
    c.append(...k.split(" ").map((x) => Object.assign(document.createElement("kbd"), { className: "kbd kbd-sm", textContent: x })));
    r.append(el("flex-1", d), c);
    return r;
  }));
  return box;
}));
$("keys-btn").addEventListener("click", () => keys.showModal());
$("settings-btn").addEventListener("click", () => {
  vimToggle.checked = localStorage.getItem("mjcad.vim") !== "0";
  settings.showModal();
  fetch(API + "settings").then((r) => r.json()).then((s) => (hwToggle.checked = s.hw_collision === "detailed")).catch(() => {});
});
hwToggle.addEventListener("change", () =>
  fetch(API + "settings", { method: "POST", body: JSON.stringify({ hw_collision: hwToggle.checked ? "detailed" : "simple" }) }).catch(() => {}));
vimToggle.addEventListener("change", () => {
  localStorage.setItem("mjcad.vim", vimToggle.checked ? "1" : "0");
  vim.sync();
});
addEventListener("keydown", (e) => {
  const t = e.target;
  if (e.key !== "?" || e.metaKey || e.ctrlKey || e.altKey || t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || keys.open) return;
  e.preventDefault();
  keys.showModal();
});
$("folder").querySelector("button")?.addEventListener("mousedown", (e) => {
  if (!$("folder").matches(":focus-within")) return;
  e.preventDefault();
  /** @type {HTMLElement} */ (document.activeElement).blur();
});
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
