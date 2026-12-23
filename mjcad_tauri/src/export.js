import { save } from "@tauri-apps/plugin-dialog";

import { API, pill } from "./api.js";
import { $, el } from "./dom.js";

/** @type {Record<string, [string, string]>} */
const FORMATS = {
  "3mf": ["3MF", "For 3D printing."],
  step: ["STEP", "For editing in other CAD software."],
  stl: ["STL", "A mesh for older slicers."],
  pdf: ["PDF", "Drawings with dimensions and a parts list."],
};
const dlg = /** @type {HTMLDialogElement} */ ($("export")), hw = /** @type {HTMLInputElement} */ ($("export-hw"));
const saveBtn = /** @type {HTMLButtonElement} */ ($("export-save"));
const radios = /** @type {NodeListOf<HTMLInputElement>} */ (dlg.querySelectorAll("input[type=radio]"));
const format = () => [...radios].find((r) => r.checked)?.value ?? "3mf";
const isHw = (/** @type {string} */ l) => l.slice(l.lastIndexOf("/") + 1).startsWith("hw_");

/** @type {Set<string>} */ const on = new Set();
/** @type {string[]} */ let all = [];
/** @type {(() => void)[]} */ let syncs = [];
let file = "", selected = false, busy = false, timer = 0;

function sync() {
  syncs.forEach((f) => f());
  $("export-count").textContent = `${on.size} of ${all.length} selected`;
  saveBtn.disabled = all.length > 1 && !on.size;
}

const setHw = () => (all.filter(isHw).forEach((l) => (hw.checked ? on.add(l) : on.delete(l))), sync());

function renderList() {
  /** @type {Map<string, string[]>} */
  const groups = new Map();
  for (const l of all) {
    const g = l.slice(0, Math.max(0, l.lastIndexOf("/")));
    groups.set(g, [...(groups.get(g) ?? []), l]);
  }
  syncs = [];
  const box = (/** @type {string} */ cls, /** @type {string[]} */ ls, /** @type {string} */ text) => {
    const row = Object.assign(document.createElement("label"), { className: "flex items-center gap-2 h-8 shrink-0 cursor-pointer " + cls });
    const cb = Object.assign(document.createElement("input"), { type: "checkbox", className: "checkbox checkbox-sm" });
    cb.onchange = () => (ls.forEach((l) => (cb.checked ? on.add(l) : on.delete(l))), sync());
    syncs.push(() => {
      const n = ls.filter((l) => on.has(l)).length;
      cb.checked = n === ls.length;
      cb.indeterminate = n > 0 && n < ls.length;
    });
    row.append(cb, el("truncate", text));
    return row;
  };
  $("export-list").replaceChildren(...[...groups].flatMap(([g, ls]) => [
    ...(g ? [box("px-2 font-semibold", ls, `${g} (${ls.length})`)] : []),
    ...ls.map((l) => box(g ? "pl-8" : "pl-2", [l], l.slice(l.lastIndexOf("/") + 1))),
  ]));
}

/** @param {string} name the project name */
export function openExport(name) {
  /** @type {{ labels: string[], picked: string[] }} */
  const d = { labels: [], picked: [] };
  dispatchEvent(new CustomEvent("mjcad:bodies", { detail: d }));
  if (busy || !d.labels.length) return;
  all = d.labels;
  file = name.replace(/[\\/:*?"<>|]/g, "_").trim().slice(0, 60) || "model";
  selected = d.picked.length > 0;
  hw.checked = format() === "step";
  on.clear();
  (selected ? d.picked : all.filter((l) => hw.checked || !isHw(l))).forEach((l) => on.add(l));
  if (selected) hw.checked = all.some((l) => isHw(l) && on.has(l));
  $("export-note").textContent = selected ? "Using the current selection" : "";
  $("export-error").textContent = "";
  $("export-hint").textContent = FORMATS[format()][1];
  $("export-bodies").classList.toggle("hidden", all.length < 2);
  renderList();
  sync();
  dlg.showModal();
}

radios.forEach((r) => r.addEventListener("change", () => {
  $("export-hint").textContent = FORMATS[format()][1];
  if (selected) return;
  hw.checked = format() === "step";
  setHw();
}));
$("export-all").addEventListener("click", () => (all.forEach((l) => (isHw(l) && !hw.checked ? on.delete(l) : on.add(l))), sync()));
$("export-none").addEventListener("click", () => (on.clear(), sync()));
hw.addEventListener("change", setHw);

saveBtn.addEventListener("click", async () => {
  const ext = format(), bodies = all.length > 1 ? all.filter((l) => on.has(l)) : all;
  $("export-error").textContent = "";
  try {
    let path = await save({ defaultPath: `${file}.${ext}`, filters: [{ name: FORMATS[ext][0], extensions: [ext] }] });
    if (!path) return;
    if (!path.toLowerCase().endsWith("." + ext)) path += "." + ext;
    dlg.close();
    busy = true;
    clearTimeout(timer);
    pill("export", "Exporting…");
    const r = await fetch(API + "export", { method: "POST", body: JSON.stringify({ path, bodies }) });
    if (!r.ok) throw new Error((await r.text()) || `Export failed (HTTP ${r.status})`);
    pill("export", "Exported");
    timer = setTimeout(() => pill("export", null), 1500);
  } catch (err) {
    pill("export", null);
    $("export-error").textContent = err instanceof Error ? err.message : String(err);
    if (!dlg.open) dlg.showModal();
  } finally {
    busy = false;
  }
});
