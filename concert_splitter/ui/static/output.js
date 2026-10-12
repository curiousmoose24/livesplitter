// The output folder and its picker. The folders are on the server (the container's
// output_root), so the picker browses them through the API, not the browser's dialog.

import { el, get, post, put } from "./api.js";

const $ = (id) => document.getElementById(id);

function say(id, text, error = false) {
  $(id).className = error ? "message small error" : "message small";
  $(id).textContent = text;
}

// ``report(text, error)``: the page's message line.
export function setupOutput(report) {
  const dialog = $("folder-picker");
  let here = null; // the listing the picker shows

  async function show(path) {
    try {
      here = await get(path ? `/folders?path=${encodeURIComponent(path)}` : "/folders");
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

  async function load() {
    const s = await get("/settings");
    $("output-dir").textContent = s.output_dir;
    return s.output_dir;
  }

  $("choose-output").addEventListener("click", async () => {
    $("picker-name").value = "";
    say("picker-message", "");
    dialog.showModal();
    let start = null;
    try {
      start = await load();
    } catch {
      /* show the root */
    }
    await show(start);
    if (start && here?.path !== start) await show(null); // outside the root now: start there
  });

  $("picker-up").addEventListener("click", () => here?.parent && show(here.parent));

  const create = async () => {
    const name = $("picker-name").value.trim();
    if (!name || !here) return;
    try {
      const made = await post("/folders", { parent: here.path, name });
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
      const saved = await put("/settings", { output_dir: here.path });
      $("output-dir").textContent = saved.output_dir;
      report(`Output folder saved: exports go to ${saved.output_dir}. Albums already exported stay.`);
      dialog.close();
    } catch (e) {
      say("picker-message", e.message, true);
    }
  });

  load().catch((e) => report(`Output folder unknown: ${e.message}`, true));
}
