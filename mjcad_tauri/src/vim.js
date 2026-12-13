/** @param {HTMLTextAreaElement} t @param {HTMLElement} badge @param {() => void} submit */
export function attachVim(t, badge, submit) {
  const enabled = () => localStorage.getItem("mjcad.vim") !== "0";
  let normal = false, reg = "", pend = "";
  /** @param {string | undefined} c */
  const cls = (c) => (!c || /\s/.test(c) ? 0 : /\w/.test(c) ? 1 : 2);
  /** @param {number} p */
  const ls = (p) => (p && t.value.lastIndexOf("\n", p - 1) + 1);
  /** @param {number} p */
  const le = (p) => { const i = t.value.indexOf("\n", p); return i < 0 ? t.value.length : i; };
  /** @param {number} p */
  const wend = (p) => { const c = cls(t.value[p]); let i = p; while (c && cls(t.value[i]) === c) i++; return i; };

  /** @param {boolean} on */
  const mode = (on) => {
    normal = on && enabled();
    pend = "";
    badge.textContent = normal ? "NORMAL" : "INSERT";
    badge.className = "badge badge-sm " + (normal ? "badge-info" : "badge-warning") + (enabled() ? "" : " hidden");
    t.style.caretColor = normal ? "transparent" : "";
  };
  /** @param {number} p */
  const show = (p) => {
    p = Math.max(0, Math.min(p, t.value.length));
    if (p && p === le(p) && p > ls(p)) p--;
    t.setSelectionRange(p, p + (t.value[p] && t.value[p] !== "\n" ? 1 : 0));
  };
  /** @param {number} a @param {number} b @param {string} [text] */
  const edit = (a, b, text = "") => {
    if (a === b && !text) return;
    t.setSelectionRange(a, b);
    document.execCommand(text ? "insertText" : "delete", false, text);
  };
  /** @param {number} a @param {number} b */
  const cut = (a, b) => { reg = t.value.slice(a, b); edit(a, b); };
  /** @param {number} at */
  const insert = (at) => { mode(false); t.setSelectionRange(at, at); };

  /** @type {Record<string, (p: number) => number>} */
  const moves = {
    h: (p) => Math.max(p - 1, ls(p)),
    l: (p) => Math.min(p + 1, le(p)),
    j: (p) => { const e = le(p); return e >= t.value.length ? p : Math.min(e + 1 + p - ls(p), le(e + 1)); },
    k: (p) => { const a = ls(p); return a ? Math.min(ls(a - 1) + p - a, a - 1) : p; },
    w: (p) => { let i = wend(p); while (i < t.value.length && cls(t.value[i]) === 0) i++; return i; },
    b: (p) => { let i = p - 1; while (i > 0 && cls(t.value[i]) === 0) i--; const c = cls(t.value[i]); while (i > 0 && cls(t.value[i - 1]) === c) i--; return Math.max(i, 0); },
    e: (p) => { let i = p + 1; while (i < t.value.length && cls(t.value[i]) === 0) i++; const c = cls(t.value[i]); while (c && cls(t.value[i + 1]) === c) i++; return i; },
    0: ls,
    "^": (p) => ls(p) + t.value.slice(ls(p)).search(/\S|\n|$/),
    $: le,
    gg: () => 0,
    G: () => ls(t.value.length),
  };

  /** @type {Record<string, (p: number) => void>} */
  const cmds = {
    i: (p) => insert(p),
    a: (p) => insert(Math.min(p + 1, le(p))),
    I: (p) => insert(moves["^"](p)),
    A: (p) => insert(le(p)),
    o: (p) => { edit(le(p), le(p), "\n"); insert(t.selectionStart); },
    O: (p) => { const a = ls(p); edit(a, a, "\n"); insert(a); },
    x: (p) => cut(p, Math.min(p + 1, le(p))),
    D: (p) => cut(p, le(p)),
    C: (p) => { cut(p, le(p)); insert(p); },
    dw: (p) => cut(p, Math.min(moves.w(p), le(p))),
    cw: (p) => { cut(p, wend(p)); insert(p); },
    cc: (p) => { cut(ls(p), le(p)); insert(ls(p)); },
    dd: (p) => {
      const a = ls(p), b = le(p), last = b >= t.value.length;
      reg = t.value.slice(a, b) + "\n";
      edit(last ? Math.max(a - 1, 0) : a, last ? b : b + 1);
    },
    u: () => void document.execCommand("undo"),
    p: (p) => {
      const b = le(p);
      if (reg.endsWith("\n")) {
        if (b < t.value.length) edit(b + 1, b + 1, reg);
        else edit(b, b, "\n" + reg.slice(0, -1));
        t.setSelectionRange(b + 1, b + 1);
      } else if (reg) {
        const q = t.value ? Math.min(p + 1, b) : 0;
        edit(q, q, reg);
        t.setSelectionRange(q + reg.length - 1, q + reg.length - 1);
      }
    },
  };

  t.addEventListener("keydown", (e) => {
    if (e.isComposing || !enabled()) return;
    if (e.key === "Escape") {
      if (normal) { mode(false); t.blur(); return; }
      const p = t.selectionStart;
      mode(true);
      show(Math.max(p - 1, ls(p)));
      return;
    }
    if (!normal || e.metaKey || e.ctrlKey) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (e.key === "Enter") return submit();
    if (e.key.length > 1) return;
    const k = pend + e.key, p = t.selectionStart;
    pend = "";
    if (k === "g" || k === "d" || k === "c") { pend = k; return; }
    if (moves[k]) return show(moves[k](p));
    if (!cmds[k]) return;
    cmds[k](p);
    if (normal) show(t.selectionStart);
  });
  mode(false);
  return { insert: () => mode(false), sync: () => mode(false) };
}
