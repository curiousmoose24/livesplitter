// The "Add a recording" box: a link field at its top, the rest a drop zone that opens the
// file picker when clicked. Dropped or chosen files are uploaded, links become jobs.

import { el, post } from "./api.js";

const URL_RE = /^https?:\/\/\S+$/i;

// Links in dragged text: a uri-list (one per line, "#" comments) or plain text.
export function linksIn(text) {
  return text
    .split(/\s+/)
    .map((s) => s.trim())
    .filter((s) => URL_RE.test(s));
}

function item(name) {
  const bar = el("progress", { max: 1, value: 0 });
  const state = el("span", { class: "muted" }, "waiting");
  const node = el("li", {}, el("span", { class: "name" }, name), bar, state);
  document.getElementById("uploads").prepend(node);
  return {
    progress: (f) => (bar.value = f),
    done: (job) => {
      bar.remove();
      state.replaceWith(el("a", { href: `#job=${job.id}` }, "added: open it"));
    },
    remove: () => node.remove(),
    fail: (msg) => {
      bar.remove();
      state.remove();
      node.append(el("span", { class: "error" }, msg));
    },
  };
}

// XHR, not fetch: fetch can't report upload progress (concert files run to GBs).
function upload(file, row) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/jobs/upload?filename=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => e.lengthComputable && row.progress(e.loaded / e.total);
    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        /* not JSON */
      }
      if (xhr.status === 201) resolve(data);
      else reject(new Error(`${xhr.status}: ${data?.detail ?? xhr.statusText}`));
    };
    xhr.onerror = () => reject(new Error("upload failed (connection lost?)"));
    xhr.send(file);
  });
}

export function setupAdd(onAdded) {
  const box = document.getElementById("drop"); // the whole box takes drops
  const pick = document.getElementById("drop-pick"); // below the link field: the file picker
  const picker = document.getElementById("files");
  let queue = Promise.resolve(); // one upload at a time: kinder to the disk and the link

  function addFiles(files) {
    for (const file of files) {
      const row = item(file.name);
      queue = queue.then(async () => {
        try {
          row.done(await upload(file, row));
          onAdded();
        } catch (e) {
          row.fail(e.message);
        }
      });
    }
  }

  async function addLinks(links) {
    for (const source of links) {
      const row = item(source);
      try {
        await post("/jobs", { source });
        row.remove(); // a link's job is in the list: nothing more to say (failures stay)
        onAdded();
      } catch (e) {
        row.fail(e.message);
      }
    }
  }

  // A drop anywhere else on the page must not navigate away to the file.
  for (const type of ["dragover", "drop"]) {
    document.addEventListener(type, (ev) => ev.preventDefault());
  }
  // Highlighted while something is dragged over it. Entering a child (the link field) is a
  // leave of the box and an enter of the child, so enters and leaves are counted (a leave's
  // relatedTarget would say where it went, but some browsers leave it null when dragging).
  let inside = 0;
  box.addEventListener("dragenter", () => {
    inside += 1;
    box.classList.add("over");
  });
  box.addEventListener("dragleave", () => {
    inside = Math.max(0, inside - 1);
    if (!inside) box.classList.remove("over");
  });
  box.addEventListener("drop", (ev) => {
    inside = 0;
    box.classList.remove("over");
    const dt = ev.dataTransfer;
    if (dt.files.length) return addFiles([...dt.files]);
    const links = linksIn(dt.getData("text/uri-list") || dt.getData("text/plain"));
    if (links.length) addLinks(links);
    else item("(dropped text)").fail("no file or http(s) link in what was dropped");
  });
  pick.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      picker.click();
    }
  });
  picker.addEventListener("change", () => {
    addFiles([...picker.files]);
    picker.value = "";
  });
  const input = document.getElementById("url");
  const hint = input.placeholder;
  // Nothing typed: said in the field itself (pressing Enter again adds no error rows).
  function markEmpty(empty) {
    input.classList.toggle("invalid", empty);
    input.placeholder = empty ? "Can't be empty" : hint;
    if (empty) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
  }
  input.addEventListener("input", () => markEmpty(false));
  document.getElementById("link").addEventListener("submit", (ev) => {
    ev.preventDefault();
    if (!input.value.trim()) {
      input.value = "";
      markEmpty(true);
      input.focus();
      return;
    }
    const links = linksIn(input.value);
    if (!links.length) return item(input.value).fail("not an http(s) link");
    input.value = "";
    addLinks(links);
  });
  // Pasting a link anywhere on the page (outside a text field) adds it too.
  document.addEventListener("paste", (ev) => {
    if (ev.target.closest("input, textarea")) return;
    const links = linksIn(ev.clipboardData.getData("text"));
    if (links.length) addLinks(links);
  });
}
