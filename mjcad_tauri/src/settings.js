import { API } from "./api.js";
import { $, el } from "./dom.js";

/** @typedef {{ hw_collision?: string, printers?: string[], send_printers?: boolean, provider?: string, google_model?: string, has_google_api_key?: boolean, google_api_key_source?: string }} Settings */
/** @typedef {{ id: string, name?: string }} GoogleModel */
/** @typedef {{ id: string, brand: string, model: string, tech: string, volume: number[] }} Printer */
/** @typedef {"settings" | "env" | "none"} KeySource */

const dlg = /** @type {HTMLDialogElement} */ ($("settings"));
const input = (/** @type {string} */ id) => /** @type {HTMLInputElement} */ ($(id));
const select = (/** @type {string} */ id) => /** @type {HTMLSelectElement} */ ($(id));
const button = (/** @type {string} */ id) => /** @type {HTMLButtonElement} */ ($(id));
const vimToggle = input("vim-toggle"), unitsSelect = select("units-select");
const hwToggle = input("hw-toggle"), sendToggle = input("send-printers-toggle");
const providerSelect = select("provider-select"), modelSelect = select("google-model-select");
const keyInput = input("google-key-input"), keySave = button("google-key-save"), keyClear = button("google-key-clear");
const modelsRefresh = button("google-models-refresh");
const search = input("printer-search"), printerList = $("printer-list");

/** @type {Settings} */ let state = {};
let googleModel = "gemini-4-carbon";
/** @type {GoogleModel[]} */ let models = [];
/** @type {KeySource} */ let keySource = "none";
let modelsReq = 0;
/** @type {Printer[] | null} */ let printers = null;
/** @type {Set<string>} */ let picked = new Set();

const fail = (/** @type {string} */ text) => ($("settings-error").textContent = text);
const message = (/** @type {unknown} */ e) => (e instanceof Error ? e.message : String(e));

/** @returns {Promise<Settings>} */
async function fetchSettings() {
  const r = await fetch(API + "settings", { signal: AbortSignal.timeout(3000) });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

/** Saves a change; on failure shows why and puts the controls back. @param {object} patch */
async function save(patch) {
  fail("");
  try {
    const r = await fetch(API + "settings", { method: "POST", body: JSON.stringify(patch) });
    if (!r.ok) throw new Error((await r.text()).trim() || `HTTP ${r.status}`);
    state = { ...state, ...patch };
    return true;
  } catch (e) {
    fail(`Could not save: ${message(e)}`);
    apply(state);
    return false;
  }
}

const syncProvider = () => $("google-settings").classList.toggle("hidden", providerSelect.value !== "google");

/** @param {Settings} s */
function apply(s) {
  hwToggle.checked = s.hw_collision === "detailed";
  sendToggle.checked = !!s.send_printers;
  picked = new Set(s.printers ?? []);
  renderPrinters();
  providerSelect.value = s.provider === "google" ? "google" : "claude";
  googleModel = s.google_model || "gemini-4-carbon";
  syncProvider();
  renderModels();
}

/** @param {Settings} s @returns {KeySource} */
const keySourceOf = (s) =>
  s.google_api_key_source === "settings" || s.google_api_key_source === "env" || s.google_api_key_source === "none"
    ? s.google_api_key_source
    : s.has_google_api_key ? "settings" : "none";

const KEY_STATUS = { settings: "API key saved", env: "Using GEMINI_API_KEY env var", none: "Enter a Google AI API key to use Gemini." };

/** @param {KeySource} source @param {string} [status] @param {boolean} [isError] */
function syncKey(source, status = KEY_STATUS[source], isError = false) {
  keySource = source;
  keyInput.placeholder = source === "settings" ? "Saved (paste to replace)" : source === "env" ? "Using GEMINI_API_KEY env var" : "Paste Gemini API key";
  keyClear.classList.toggle("hidden", source !== "settings");
  const s = $("google-key-status");
  s.textContent = status;
  s.classList.toggle("text-error", isError);
  s.classList.toggle("opacity-60", !isError);
}

function renderModels() {
  const list = googleModel && !models.some((m) => m.id === googleModel) ? [{ id: googleModel, name: googleModel }, ...models] : models;
  modelSelect.replaceChildren(...list.map((m) => new Option(m.name && m.name !== m.id ? `${m.name} (${m.id})` : m.id, m.id)));
  modelSelect.value = googleModel;
}

async function loadModels() {
  const req = ++modelsReq;
  modelsRefresh.disabled = true;
  try {
    const r = await fetch(API + "google/models");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    if (req !== modelsReq) return;
    models = Array.isArray(data.models) ? data.models : [];
    if (data.live && models.length && !models.some((m) => m.id === googleModel)) {
      googleModel = models[0].id;
      save({ google_model: googleModel });
    }
    renderModels();
    if (data.live) syncKey(keySource, `Loaded ${models.length} models` + (keySource === "env" ? " (from env key)" : ""));
    else if (keySource === "none") syncKey("none");
    else if (data.error) syncKey(keySource, String(data.error), true);
    else syncKey(keySource, "Using fallback model list.");
  } catch (e) {
    if (req === modelsReq) syncKey(keySource, `Could not load models: ${message(e)}`, true);
  } finally {
    if (req === modelsReq) modelsRefresh.disabled = false;
  }
}

async function saveKey() {
  const key = keyInput.value.trim();
  if (!key || keySave.disabled) return;
  keySave.disabled = true;
  if (await save({ google_api_key: key })) {
    keyInput.value = "";
    syncKey("settings", "API key saved — loading models…");
    await loadModels();
  }
  keySave.disabled = false;
}

async function clearKey() {
  keyClear.disabled = true;
  if (await save({ google_api_key: "" })) {
    keyInput.value = "";
    const source = keySourceOf(await fetchSettings().catch(() => ({})));
    syncKey(source, source === "env" ? "Saved key cleared — using GEMINI_API_KEY env var" : KEY_STATUS[source]);
    await loadModels();
  }
  keyClear.disabled = false;
}

function renderPrinters() {
  const q = search.value.trim().toLowerCase();
  printerList.replaceChildren();
  if (!printers) return void (printerList.textContent = "Backend has no printer list yet");
  /** @type {string | null} */ let brand = null;
  for (const p of printers.filter((p) => (p.brand + " " + p.model).toLowerCase().includes(q))) {
    if (p.brand !== brand) printerList.append(el("font-semibold mt-2 first:mt-0", (brand = p.brand)));
    const l = Object.assign(document.createElement("label"), { className: "flex items-center gap-2 py-1 cursor-pointer" });
    const c = Object.assign(document.createElement("input"), { type: "checkbox", className: "checkbox checkbox-sm", checked: picked.has(p.id) });
    c.onchange = () => {
      c.checked ? picked.add(p.id) : picked.delete(p.id);
      save({ printers: [...picked] });
    };
    l.append(c, el("", `${p.model} · ${p.tech} · ${p.volume.join("×")} mm`));
    printerList.append(l);
  }
}

async function open() {
  if (dlg.open) return;
  vimToggle.checked = localStorage.getItem("mjcad.vim") !== "0";
  unitsSelect.value = localStorage.getItem("mjcad.units") ?? "mm";
  keyInput.value = "";
  fail("");
  const s = await fetchSettings().catch(() => null);
  for (const section of dlg.querySelectorAll("section[data-backend]")) section.toggleAttribute("inert", !s);
  if (s) {
    apply((state = s));
    syncKey(keySourceOf(s));
    if (providerSelect.value === "google") loadModels();
  }
  dlg.showModal();
  if (!s) fail("Could not load settings from the backend. Close this dialog and open it again to retry.");
  if (!printers) fetch(API + "printers").then((r) => (r.ok ? r.json() : Promise.reject())).then((p) => ((printers = p), renderPrinters())).catch(() => renderPrinters());
}

/** @param {() => void} onVim called after the vim setting changes */
export function initSettings(onVim) {
  const tabs = [...dlg.querySelectorAll("nav button")];
  for (const tab of tabs) tab.addEventListener("click", () => tabs.forEach((t) => {
    t.classList.toggle("menu-active", t === tab);
    t.setAttribute("aria-current", String(t === tab));
    $(t.getAttribute("aria-controls") ?? "").hidden = t !== tab;
  }));
  $("settings-btn").addEventListener("click", open);
  unitsSelect.addEventListener("change", () => {
    localStorage.setItem("mjcad.units", unitsSelect.value);
    dispatchEvent(new Event("mjcad:units"));
  });
  vimToggle.addEventListener("change", () => {
    localStorage.setItem("mjcad.vim", vimToggle.checked ? "1" : "0");
    onVim();
  });
  providerSelect.addEventListener("change", async () => {
    syncProvider();
    if ((await save({ provider: providerSelect.value })) && providerSelect.value === "google") loadModels();
  });
  keySave.addEventListener("click", saveKey);
  keyInput.addEventListener("change", saveKey);
  keyInput.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.isComposing) return;
    e.preventDefault();
    saveKey();
  });
  keyClear.addEventListener("click", clearKey);
  modelSelect.addEventListener("change", () => save({ google_model: (googleModel = modelSelect.value) }));
  modelsRefresh.addEventListener("click", loadModels);
  sendToggle.addEventListener("change", () => save({ send_printers: sendToggle.checked }));
  hwToggle.addEventListener("change", () => save({ hw_collision: hwToggle.checked ? "detailed" : "simple" }));
  search.addEventListener("input", renderPrinters);
}
