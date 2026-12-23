import { marked } from "marked";
import DOMPurify from "dompurify";
import { API, fetchRetry, pill } from "./api.js";
import { attachVim } from "./vim.js";
import { $, el, typing } from "./dom.js";
import { drawTimeline } from "./timeline.js";
import { syncMenu } from "./menu.js";
import { openExport } from "./export.js";
import { initSettings } from "./settings.js";
import "./shortcuts.js";

/** @typedef {{ id: number, parent: number | null, prompt: string, reply: string, images: string[], name?: string | null }} Node */
/** @typedef {{ root: number, base: number, prompt: string, status: string }} Run */

const [panel, dot, toggle, arrow, stopIcon, histBtn, timeline] = ["panel", "dot", "toggle", "arrow", "stop-icon", "history", "timeline"].map($);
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
/** @type {string | null} */ let error = null;
let status = "", note = "";
/** @type {Set<number>} */ const submitting = new Set();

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

/** @param {number} root */
const lastOf = (root) => nodes.filter((n) => rootOf(n.id) === root).at(-1)?.id ?? root;

/** @param {number} root */
const nameOf = (root) => (nodes[root]?.name || nodes.find((n) => n.parent === root)?.prompt || "Empty project").replace(/\s+/g, " ");

const newProject = () => go("new", "", -1, true);
const menuActions = {
  newProject,
  openProject: (/** @type {number} */ id) => go("checkout", String(lastOf(id)), lastOf(id), true),
  rename: () => openRename(nameOf(rootOf(current))),
  exportModel: () => void (switching === null && openExport(nameOf(rootOf(current)))),
};

const renameDlg = /** @type {HTMLDialogElement} */ ($("rename")), renameInput = /** @type {HTMLInputElement} */ ($("rename-input"));
/** @param {string} text */
function openRename(text) {
  renameInput.value = text;
  renameDlg.showModal();
  renameInput.select();
}
async function saveRename() {
  renameDlg.close();
  await fetch(API + "rename", { method: "POST", body: JSON.stringify({ id: rootOf(current), name: renameInput.value.trim() }) }).catch(() => {});
  refresh();
}
$("rename-save").addEventListener("click", saveRename);
renameInput.addEventListener("keydown", (e) => e.key === "Enter" && saveRename());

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
  renderQueue();
  lock(pending !== null);
  syncMenu(rootOf(current), nodes.filter((n) => n.parent === null).map((r) => ({ id: r.id, name: nameOf(r.id), running: runs.some((x) => x.root === r.id) })), menuActions);
  drawTimeline({ nodes, root: rootOf(current), current, switching, runs }, (id) => go("checkout", String(id), id));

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
  if ((e.key !== "i" && e.key !== "/") || typing(e)) return;
  e.preventDefault();
  vim.insert();
  input.focus();
});
initSettings(vim.sync);
