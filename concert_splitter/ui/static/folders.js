// The default input and output folders, and the picker for them. The folders are on the
// server (under the container's input_root / output_root), so the picker browses them
// through the API, not the browser's dialog. One dialog serves both.

import { el, get, post, put } from "./api.js";

const $ = (id) => document.getElementById(id);

const TITLES = { input: "Choose the input folder", output: "Choose output location" };
const SAVED = {
  input: (p) => `Input folder saved: new recordings are picked up from ${p} (uploads land there too).`,
  output: (p) => `Output folder saved: exports go to ${p}. Albums already exported stay.`,
};

function say(id, text, error = false) {
  $(id).className = error ? "message small error" : "message small";
  $(id).textContent = text;
}

// The picker: open with ``choose(which, start, use)``; ``use(path)`` saves the choice.
let which = "output";
let here = null; // the listing the picker shows
let onUse = null;
let wired = false;

async function show(path) {
  const query = new URLSearchParams({ which });
  if (path) query.set("path", path);
  try {
    here = await get(`/folders?${query}`);
  } catch (e) {
    say("picker-message", e.message, true);
    return;
  }
  const readOnly = !here.writable;
  say("picker-message", readOnly ? "The service can't write to this folder." : "", readOnly);
  $("picker-path").textContent = here.path;
  $("picker-up").disabled = here.parent === null;
  $("picker-use").disabled = readOnly;
  const items = here.folders.map((name) => {
    const open = () => show(`${here.path}/${name}`);
    const onkeydown = (ev) => {
      if (ev.key !== "Enter") return;
      ev.preventDefault(); // not the dialog's default button
      open();
    };
    return el("li", { tabindex: 0, onclick: open, onkeydown }, `📁 ${name}`);
  });
  $("picker-folders").replaceChildren(
    ...(items.length ? items : [el("li", { class: "empty" }, "No subfolders")]),
  );
}

function wire() {
  if (wired) return;
  wired = true;
  $("picker-up").addEventListener("click", () => here?.parent && show(here.parent));
  const create = async () => {
    const name = $("picker-name").value.trim();
    if (!name || !here) return;
    try {
      const made = await post("/folders", { parent: here.path, name, which });
      $("picker-name").value = "";
      await show(made.path);
    } catch (e) {
      say("picker-message", e.message, true);
    }
  };
  $("picker-create").addEventListener("click", create);
  $("picker-name").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault(); // not the dialog's default button
      create();
    }
  });
  $("picker-use").addEventListener("click", async () => {
    try {
      await onUse(here.path);
      $("folder-picker").close();
    } catch (e) {
      say("picker-message", e.message, true);
    }
  });
}

// Inside a job's row on the job list this page is as tall as its content, so a modal
// centred in it can be far off screen: put it where the job list is scrolled to.
function placeInView(dialog) {
  const frame = window.frameElement;
  if (!frame) return;
  const pane = frame.closest(".jobs-pane"); // the list's scrolling column, under its header
  const paneTop = pane ? Math.max(0, pane.getBoundingClientRect().top) : 0;
  const visibleTop = Math.max(0, paneTop - frame.getBoundingClientRect().top);
  Object.assign(dialog.style, { position: "absolute", top: `${visibleTop + 24}px`, marginTop: "0" });
}

async function choose(kind, start, use) {
  wire();
  placeInView($("folder-picker"));
  which = kind;
  onUse = use;
  $("picker-title").textContent = TITLES[kind];
  $("picker-name").value = "";
  say("picker-message", "");
  $("folder-picker").showModal();
  await show(start);
  if (start && here?.path !== start) await show(null); // outside the root now: start there
}

// A folder setting: ``labelId`` shows it, ``buttonId`` opens the picker for it.
// ``report(text, error)``: the page's message line.
export function setupFolder(kind, buttonId, labelId, report) {
  const field = `${kind}_dir`;
  const load = async () => {
    const s = await get("/settings");
    $(labelId).textContent = s[field];
    return s[field];
  };
  $(buttonId).addEventListener("click", async () => {
    let start = null;
    try {
      start = await load();
    } catch {
      /* show the root */
    }
    await choose(kind, start, async (path) => {
      const saved = await put("/settings", { [field]: path });
      $(labelId).textContent = saved[field];
      report(SAVED[kind](saved[field]));
    });
  });
  load().catch((e) => report(`${kind === "input" ? "Input" : "Output"} folder unknown: ${e.message}`, true));
}
