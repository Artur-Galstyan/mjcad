import { $, dialogOpen, el, typing } from "./dom.js";

/** @type {[string, string[][]][]} */
const KEYS = [
  ["Global", [["⌘N", "New project"], ["⌘S", "Export"], ["⌘,", "Settings"], ["i /", "Focus prompt"], ["fn fn", "Dictate into the prompt (macOS dictation)"], ["?", "This cheatsheet"]]],
  ["Prompt", [["Enter", "Send (queues while the agent runs)"], ["Shift+Enter", "Newline"], ["Esc", "Normal mode"], ["Esc Esc", "Leave prompt"], ["h j k l", "Move"], ["w b e", "Word motions"], ["0 ^ $", "Line start / first char / end"], ["gg G", "First / last line"], ["i a I A o O", "Enter insert mode"], ["x dd D C cc dw cw", "Delete / change"], ["u", "Undo"], ["p", "Paste"], ["Enter", "Send (normal mode)"]]],
  ["Viewer", [["h l", "Orbit left / right"], ["j k", "Orbit down / up"], ["H J K L", "Pan"], ["+ -", "Zoom"], ["f", "Fit"], ["Esc", "Clear selection"], ["b", "Focus bodies list"], ["B", "Show / hide bodies list"], ["x", "Hide selected"], ["o", "Isolate selected"], ["s", "Section view"], ["e", "Explode view"], ["g", "Joints view"], ["Space", "Play / pause"], ["r", "Reset pose"], ["m", "Show / hide motor speeds"], ["Click", "Drill body, face, edge, vertex"], ["Shift+Click", "Multi-select"], ["Hover", "Feature dimensions (on a selected face)"], ["Click feature", "Keep its dimensions (click again to release)"], ["Shift+Drag", "Box select"]]],
  ["Bodies list", [["j k", "Move"], ["Enter", "Select"], ["Shift+Enter", "Add to selection"], ["x", "Hide"], ["o", "Isolate"], ["za Space", "Collapse group"], ["Esc", "Back to viewer"]]],
];

const dlg = /** @type {HTMLDialogElement} */ ($("keys"));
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
$("keys-btn").addEventListener("click", () => dlg.showModal());
addEventListener("keydown", (e) => {
  if (e.key !== "?" || typing(e)) return;
  e.preventDefault();
  dlg.showModal();
});

// no key reaches the global shortcuts while a dialog is open
for (const d of document.querySelectorAll("dialog")) d.addEventListener("keydown", (e) => e.stopPropagation());
addEventListener("keydown", (e) => {
  if (dialogOpen() && !(e.target instanceof Element && e.target.closest("dialog"))) e.stopPropagation();
}, true);
