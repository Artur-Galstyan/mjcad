export const API = "http://127.0.0.1:8765/";

/**
 * Retries until the server answers with ok.
 * @template T
 * @param {string} path
 * @param {(r: Response) => Promise<T>} read
 * @returns {Promise<T>}
 */
export async function fetchRetry(path, read) {
  for (;;) {
    try {
      const r = await fetch(API + path);
      if (r.ok) return await read(r);
    } catch {}
    await new Promise((r) => setTimeout(r, 500));
  }
}

const pills = { export: "", report: "", progress: "", load: "", open: "" };

/**
 * Shows the highest-priority pending text in the #loading pill; null or "" clears one.
 * @param {keyof typeof pills} key
 * @param {string | null} text
 */
export function pill(key, text) {
  pills[key] = text ?? "";
  const t = Object.values(pills).find(Boolean);
  const el = document.getElementById("loading");
  const txt = document.getElementById("loading-text");
  if (txt && t) txt.textContent = t;
  el?.classList.toggle("hidden", !t);
}
