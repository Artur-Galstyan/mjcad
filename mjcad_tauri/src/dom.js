/** @param {string} id */
export const $ = (id) => {
  const e = document.getElementById(id);
  if (!e) throw new Error("missing #" + id);
  return e;
};

/** @param {string} cls @param {string} [text] */
export const el = (cls, text) => Object.assign(document.createElement("div"), { className: cls, textContent: text ?? "" });

export const dialogOpen = () => !!document.querySelector("dialog[open]");

/** True if a single-key shortcut must leave the event alone. @param {KeyboardEvent} e */
export const typing = (e) =>
  e.metaKey || e.ctrlKey || e.altKey || e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement;
