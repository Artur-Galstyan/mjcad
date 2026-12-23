import { Menu } from "@tauri-apps/api/menu";

import { $, dialogOpen } from "./dom.js";

let menuKey = "";

/**
 * @param {number} cur
 * @param {{ id: number, name: string, running: boolean }[]} roots
 * @param {{ newProject: () => void, openProject: (id: number) => void, rename: () => void, exportModel: () => void }} actions
 */
export async function syncMenu(cur, roots, actions) {
  if (!("__TAURI_INTERNALS__" in window)) return;
  const key = JSON.stringify([cur, roots]);
  if (key === menuKey) return;
  menuKey = key;
  const sep = /** @type {const} */ ({ item: "Separator" });
  const idle = (/** @type {() => void} */ f) => () => void (dialogOpen() || f());
  const view = (/** @type {string} */ id) => () => $(id).click();
  const m = await Menu.new({ items: [
    { text: "mjcad", items: [{ item: { About: null } }, { text: "Settings…", accelerator: "CmdOrCtrl+,", action: idle(view("settings-btn")) }, sep, { item: "Hide" }, { item: "HideOthers" }, { item: "ShowAll" }, sep, { item: "Quit" }] },
    { text: "File", items: [
      { text: "New", accelerator: "CmdOrCtrl+N", action: idle(actions.newProject) },
      { text: "Open Project", items: roots.map((r) => ({
        text: (r.name.length > 40 ? r.name.slice(0, 40) + "…" : r.name) + (r.running ? " ●" : ""),
        checked: r.id === cur,
        action: idle(() => actions.openProject(r.id)),
      })) },
      { text: "Rename Project…", action: idle(actions.rename) },
      { text: "Export…", accelerator: "CmdOrCtrl+S", action: idle(actions.exportModel) },
      sep, { item: "CloseWindow" },
    ] },
    { text: "Edit", items: [{ item: "Undo" }, { item: "Redo" }, sep, { item: "Cut" }, { item: "Copy" }, { item: "Paste" }, { item: "SelectAll" }] },
    { text: "View", items: [{ text: "Toggle Timeline", action: view("history") }, { text: "Toggle Bodies", action: view("bodies-toggle") }] },
    { text: "Window", items: [{ item: "Minimize" }, { item: "Maximize" }, sep, { item: "Fullscreen" }] },
    { text: "Help", items: [{ text: "Keyboard Shortcuts", action: idle(view("keys-btn")) }] },
  ] });
  await m.setAsAppMenu();
}
