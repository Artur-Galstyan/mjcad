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
