// Job list, the "Add a recording" box and the settings.
//
// A job opens in place: clicking its row shows its review page (/review/<id>?embed) in a
// row under it, one job at a time; clicking again closes it. #job=<id> in the address
// keeps it open across a reload. The table is rebuilt as jobs change, but never the open
// job's row: moving an iframe in the page reloads it (and loses its edits).

import { setupAdd } from "./add.js";
import { setupSetlistKey } from "./apikey.js";
import { setupFolder } from "./folders.js";
import { del, el, get, put, statusText } from "./api.js";
import { copyText } from "./copy.js";
import { clock } from "./plan.js";
import { confidenceLevel } from "./plan.js";
import { progressView } from "./progress.js";
import { setupSources } from "./sources.js";
import { createWave, handleKey } from "./wave.js";

const POLL_MS = 4000;
const POLL_BUSY_MS = 1500; // while a job runs, so its progress reads as live
let anyRunning = false;
let shownJson = null; // the jobs the table shows: rebuilt only when they change
let lastJobs = [];
let openId = jobInHash(); // the job shown in place
let openRow = null; // its row with the review page in it
let closingRow = null; // the previous one, while it slides shut
const MIN_FRAME_PX = 200;
const LOADING_PX = 240; // the height it opens to if its page is slow to come
const LOADING_WAIT_MS = 250; // till then it waits closed, to slide open once to its height
// The row's slide open runs alone: the dock's waveform and the tracklist (drawing them is
// heavy) wait for it to end, so its frames aren't dropped. They are asked for by the page
// before it is shown, so this is the open row's own promise, made with the row: it settles
// when the slide has run (from fit), or after SLIDE_WAIT_MAX_MS should its page never come.
const SLIDE_WAIT_MAX_MS = 3000;
let slideDone = Promise.resolve();
let slid = () => {};
const afterSlide = () => slideDone;
const SLIDE_MS = 520; // as .review-wrap's transition, open and shut (a fallback when there's none)

function jobInHash() {
  return new URLSearchParams(location.hash.slice(1)).get("job");
}

const COPIED_MS = 2000; // how long "Link copied" shows
const COPY_ICON =
  '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" fill="none" ' +
  'stroke="currentColor" stroke-width="1.5"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/>' +
  '<path d="M10.5 3.5v-1a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h1"/></svg>';

// "Link copied": a bubble floating above the button that was clicked. One for the page,
// outside the table, so a rebuild meanwhile (a running job's progress) can't cut it short.
const bubble = el("div", { class: "bubble", role: "status", "aria-live": "polite" });
document.body.append(bubble);
let bubbleTimer = null;

function showBubble(anchor, text, error) {
  bubble.textContent = text;
  bubble.classList.toggle("error", error);
  const r = anchor.getBoundingClientRect();
  bubble.classList.add("shown");
  const width = bubble.offsetWidth;
  const left = Math.min(Math.max(8, r.left + r.width / 2 - width / 2),
                        document.documentElement.clientWidth - width - 8); // prettier-ignore
  bubble.style.left = `${left + window.scrollX}px`;
  bubble.style.top = `${r.top + window.scrollY - bubble.offsetHeight - 8}px`;
  clearTimeout(bubbleTimer);
  bubbleTimer = setTimeout(() => bubble.classList.remove("shown"), COPIED_MS);
}

// The statuses the worker holds a job in: the API refuses to delete it then (409).
const WORKING = new Set(["ingesting", "analyzing", "exporting"]);
const TRASH_ICON =
  '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" fill="none" ' +
  'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">' +
  '<path d="M2.5 4h11M6.5 4V2.5h3V4M4 4l.7 9.5h6.6L12 4M6.8 6.5v5M9.2 6.5v5"/></svg>';

// Forget a job: its record and plan, its work folder (analysis, previews, downloads,
// covers), its log, and the plan.json in its exported album. The album's tracks, cover and
// cue sheet, and the original recording, stay (DELETE /jobs).
async function deleteJob(job, row) {
  const name = job.artist ? `${job.artist}${job.date ? ` (${job.date})` : ""}` : "this job";
  const ok = confirm(
    `Delete ${name}?\n\nIts plan, analysis files and log are removed, with the plan.json in its ` +
      "exported album, and it leaves the job list. The album's tracks, cover and cue sheet, and the " +
      "original recording, are kept.",
  );
  if (!ok) return;
  try {
    await del(`/jobs/${encodeURIComponent(job.id)}`);
  } catch (e) {
    alert(`Not deleted: ${e.message}`);
    return;
  }
  if (openId === job.id) {
    clearDock();
    clearTracklist();
    openId = null; // gone: no "unsaved changes" question
    openRow = null;
    history.replaceState(null, "", location.pathname + location.search);
  }
  row.classList.add("removing"); // fade out, then gone from the list
  setTimeout(() => {
    lastJobs = lastJobs.filter((j) => j.id !== job.id);
    shownJson = null;
    render(lastJobs);
    refresh();
  }, 200);
}

function trashButton(job) {
  const running = WORKING.has(job.status); // queued or waiting: deletable; worked on: not
  const button = el("button", {
    type: "button", class: "icon trash",
    title: running ? "Can't delete while the worker is on it" : "Delete this job",
    "aria-label": "Delete this job", disabled: running,
    onclick: (ev) => {
      ev.stopPropagation(); // not the row's click: that opens the job
      deleteJob(job, ev.currentTarget.closest("tr"));
    },
  }); // prettier-ignore
  button.innerHTML = TRASH_ICON;
  return button;
}

// The Link cell: a button that copies the job's link (a local file's path, for a file).
function linkCell(job) {
  const isUrl = /^https?:\/\//i.test(job.source);
  const what = isUrl ? "Link" : "Path";
  const button = el("button", {
    type: "button", class: "icon copy", title: `Copy: ${job.source}`,
    "aria-label": `Copy the ${what.toLowerCase()}`,
    onclick: async (ev) => {
      ev.stopPropagation(); // not the row's click: that opens the job
      const ok = await copyText(job.source);
      showBubble(ev.currentTarget ?? button, ok ? `${what} copied` : "Couldn't copy", !ok);
    },
  }); // prettier-ignore
  button.innerHTML = COPY_ICON;
  return el("td", { class: "link" }, button);
}

// --- a job opened in place ---------------------------------------------------------

// The page's height follows its content (no scrollbar of its own).
// The page's height follows its content (no scrollbar of its own); the drop-down around
// it slides to that height (CSS transition on .review-wrap).
function fit(frame, wrap) {
  const doc = frame.contentDocument;
  const main = doc?.querySelector("main");
  if (!main || frame.fitted === doc) return; // once per page ("page-ready", then "load")
  frame.fitted = doc; // a page loaded again in the frame is measured again
  frame.fitObserver?.disconnect();
  setTimeout(slid, motionOff() ? 0 : SLIDE_MS); // it slides open now
  const resize = () => {
    const px = Math.max(MIN_FRAME_PX, Math.ceil(main.getBoundingClientRect().height));
    frame.style.height = `${px}px`;
    if (!wrap.classList.contains("closing")) wrap.style.height = `${px}px`;
  };
  frame.fitObserver = new ResizeObserver(resize);
  frame.fitObserver.observe(main);
  resize();
}

// The job's cover art, blurred, behind its page: the page says which (its Cover art
// menu, live) with a "cover" event on the iframe; null: none.
function setBackdrop(backdrop, src) {
  src = src ? new URL(src, location.href).href : null; // one spelling: no needless re-fade
  if (backdrop.dataset.src === (src ?? "")) return;
  backdrop.dataset.src = src ?? "";
  backdrop.classList.remove("shown"); // fade out, then in with the new picture
  if (!src) return;
  const img = new Image();
  img.onload = () => {
    if (backdrop.dataset.src !== src) return; // changed again meanwhile
    backdrop.style.backgroundImage = `url("${src}")`;
    backdrop.classList.add("shown");
  };
  img.src = src;
}

// The job's saved cover, as its page will show it first (the same address, so the
// browser has it already): fetched when the pointer comes onto the job's row, so the
// background is there the moment the job opens.
function coverChoice(job) {
  return job?.cover ?? (job?.has_thumbnail ? "thumbnail" : "none");
}

function coverUrl(job) {
  const choice = coverChoice(job);
  return choice === "none" || !job?.n_segments ? null
    : `/jobs/${encodeURIComponent(job.id)}/cover/${choice}.jpg?v=0`; // prettier-ignore
}

const preloaded = new Map(); // url → Image (kept: the browser keeps it decoded)
const PRELOAD_JOBS = 20; // the first jobs' covers, fetched once the page is idle
const idle = (fn) => (window.requestIdleCallback ? requestIdleCallback(fn, { timeout: 2000 }) : setTimeout(fn, 300));
function preloadCover(job) {
  const url = coverUrl(job);
  if (!url || preloaded.has(url)) return;
  const img = new Image();
  img.decoding = "async";
  img.src = url;
  preloaded.set(url, img);
}

function reviewRow(id) {
  if (openRow?.dataset.id === id) return openRow;
  const job = lastJobs.find((j) => j.id === id);
  const query = new URLSearchParams({ embed: "" });
  if (coverUrl(job)) query.set("cover", coverChoice(job)); // its glass starts from it at once
  const frame = el("iframe", { src: `/review/${encodeURIComponent(id)}?${query}`, class: "review-frame",
                               title: "Review this job" }); // prettier-ignore
  const backdrop = el("div", { class: "backdrop", "aria-hidden": "true" });
  setBackdrop(backdrop, coverUrl(job)); // now, while it slides open (preloaded on hover)
  const wrap = el("div", { class: "review-wrap" }, backdrop, frame);
  // Shown once its page has drawn ("page-ready", before its pictures have loaded: the
  // cover and the background fade in on their own); "load" too, should that come first.
  const show = () => {
    fit(frame, wrap);
    frame.classList.add("shown"); // fades in over the slide
  };
  frame.addEventListener("page-ready", () => {
    trace("job page drawn");
    show();
  });
  frame.addEventListener("load", show);
  frame.addEventListener("cover", (e) => setBackdrop(backdrop, e.detail));
  frame.addEventListener("wave-wanted", (e) => mountDock(id, frame, e.detail));
  frame.addEventListener("plan", (e) => showTracklist(id, e.detail));
  openRow = el("tr", { class: "review-row", "data-id": id }, el("td", { colspan: 8 }, wrap));
  slideDone = new Promise((go) => (slid = go));
  setTimeout(slid, SLIDE_WAIT_MAX_MS);
  // Its page is drawn in a moment, mostly: the row then slides open once, to its height
  // (fit). A page slow to come opens the row part-way first, so the click shows at once.
  setTimeout(() => {
    if (!wrap.style.height) wrap.style.height = `${LOADING_PX}px`;
  }, LOADING_WAIT_MS);
  return openRow;
}

// Slide the open row shut, then take it out (it stays in the table until then).
function slideShut(row) {
  const wrap = row.querySelector(".review-wrap");
  closingRow = row;
  wrap.style.height = `${wrap.getBoundingClientRect().height}px`;
  wrap.classList.add("closing");
  void wrap.offsetHeight; // from the current height
  wrap.style.height = "0px";
  const done = () => {
    if (closingRow !== row) return;
    closingRow = null;
    render(lastJobs);
  };
  if (motionOff()) return done(); // no slide: gone at once
  wrap.addEventListener("transitionend", (e) => e.propertyName === "height" && done(), { once: true });
  setTimeout(done, SLIDE_MS + 100); // no transitionend after all: still goes
}

const openDirty = () => {
  try {
    return Boolean(openRow?.querySelector("iframe")?.contentWindow?.reviewIsDirty?.());
  } catch {
    return false;
  }
};

// Close the open job (asking first if it has unsaved edits). False: it stays open.
function closeJob() {
  if (openId === null) return true;
  if (openDirty() && !confirm("This job has unsaved changes. Close it and lose them?")) return false;
  const row = openRow;
  clearDock();
  clearTracklist();
  openId = null;
  openRow = null;
  history.replaceState(null, "", location.pathname + location.search);
  if (row?.isConnected) slideShut(row);
  render(lastJobs);
  return true;
}

// A step of the page's, for a freeze's report (report.js).
const trace = (text) => window.livesplitterTrace?.(text);

function toggleJob(id) {
  trace(openId === id ? "job closed" : `job opened ${id.slice(0, 8)}`);
  if (openId === id) return closeJob();
  if (!closeJob()) return false;
  openId = id;
  history.replaceState(null, "", `#job=${encodeURIComponent(id)}`);
  render(lastJobs);
  document.querySelector(`tr[data-job="${CSS.escape(id)}"]`)?.scrollIntoView({ block: "start", behavior: motionOff() ? "auto" : "smooth" });
  return true;
}

// --- the tracklist: what the open job's export would write ---------------------------

// What a part of the page shows changes with a fade: the old fades out, ``change`` swaps
// it, the new fades in. One change at a time per part, in order (a job closed while the
// next one opens). The returned function takes ``change`` and resolves once it is made.
const FADE_MS = 200; // as the CSS opacity transition on the parts (.faded)
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
// No motion: the system asks for less, or lightweight graphics is on (Settings, theme.js).
function motionOff() {
  return reducedMotion.matches || "lite" in document.documentElement.dataset;
}
function fader(...ids) {
  let last = Promise.resolve();
  return (change) => {
    const parts = ids.map((id) => document.getElementById(id));
    last = last.then(() => new Promise((resolve) => {
      parts.forEach((p) => p.classList.add("faded"));
      setTimeout(() => {
        try {
          change();
        } finally {
          parts.forEach((p) => p.classList.remove("faded"));
          resolve();
        }
      }, motionOff() ? 0 : FADE_MS);
    })); // prettier-ignore
    return last;
  };
}

const swapTracklist = fader("tracklist", "outfolder");
let tracklistShown = null; // the job the Tracklist and Output folder are about (null: none)
let tracklistPuts = 0; // a fade that a newer put overtook draws nothing

// What the Tracklist and Output folder show, all of it through here: ``render`` draws it,
// for job ``id`` (null: no job). Another job's (or none) fades in; the same job's (an
// edit, its folder moved, an error) is drawn in place.
function putTracklist(id, render) {
  const put = ++tracklistPuts;
  if (tracklistShown === id) return render();
  tracklistShown = id;
  swapTracklist(() => put === tracklistPuts && render());
}

const TRACKLIST_WAIT_MS = 250; // after the last edit (a typed title: one request, not one per key)
let tracklistFor = null; // the job it shows
let tracklistPlan = null; // the plan it was asked for: asked again when a setting changes it
let tracklistTimer = null;
let tracklistAsked = 0; // answers that come back late are dropped

function tracklistEmpty(text, folderText = text) {
  document.getElementById("tracklist").replaceChildren(el("p", { class: "muted small" }, text));
  document.getElementById("outfolder").replaceChildren(el("p", { class: "muted small" }, folderText));
}

function clearTracklist() {
  tracklistFor = null;
  clearTimeout(tracklistTimer);
  tracklistAsked += 1;
  putTracklist(null, () => {
    if (tracklistFor !== null) return; // the next job's is on its way: no "open a job" between
    tracklistEmpty("Open a job to see the tracks its export will write.",
                   "Open a job to see where its export will go."); // prettier-ignore
  });
}

function showTracklist(id, planJson) {
  tracklistFor = id;
  tracklistPlan = planJson;
  clearTimeout(tracklistTimer);
  tracklistTimer = setTimeout(async () => {
    await afterSlide();
    if (tracklistFor !== id) return;
    const asked = ++tracklistAsked;
    let t;
    try {
      const res = await fetch(`/jobs/${encodeURIComponent(id)}/tracklist`, {
        method: "POST", body: planJson, headers: { "Content-Type": "application/json" },
      }); // prettier-ignore
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
      t = await res.json();
    } catch (e) {
      if (asked === tracklistAsked && tracklistFor === id) {
        putTracklist(id, () => tracklistEmpty(`Tracklist unavailable: ${e.message}`));
      }
      return;
    }
    if (asked !== tracklistAsked || tracklistFor !== id) return; // a newer edit, or closed
    putTracklist(id, () => {
      renderTracklist(t, lastJobs.find((j) => j.id === id));
      trace(`tracklist drawn (${t.tracks.length} tracks)`);
    });
  }, TRACKLIST_WAIT_MS);
}

function renderTracklist(t, job) {
  // the cover as now chosen (unsaved too): what the open row's background shows
  const live = openRow?.querySelector(".backdrop")?.dataset.src;
  const cover = live === undefined ? coverUrl(job) : live || null;
  const meta = (label, value, cls = "") =>
    value ? [el("dt", {}, label), el("dd", { class: cls, title: value }, value)] : [];
  const head = el(
    "div",
    { class: "tl-album" },
    cover ? el("img", { class: cover.includes("/thumbnail_wide.jpg") ? "tl-cover wide" : "tl-cover",
                        src: cover, alt: "" }) : null, // prettier-ignore
    el("dl", { class: "tl-meta" },
       ...meta("Artist", t.artist), ...meta("Album", t.album), ...meta("Date", t.date),
       ...meta("Genre", t.genre), ...meta("Format", t.ext.replace(".", "").toUpperCase()),
       ...meta("Folder", t.folder, "tl-folder")), // prettier-ignore
  );
  const total = t.tracks.reduce((sum, x) => sum + (x.end_s - x.start_s), 0);
  const rows = t.tracks.map((x) =>
    el("tr", { title: x.file },
       el("td", { class: "num" }, String(x.number)),
       el("td", { class: "tl-title" }, x.title, x.talk ? el("span", { class: "chip joined" }, "talk") : null,
          x.applause ? el("span", { class: "chip joined" }, "applause") : null,
          x.mbid ? el("span", { class: "tl-mb", title: `MusicBrainz recording ${x.mbid}` }, "MB") : null),
       el("td", { class: "num muted" }, clock(x.start_s)),
       el("td", { class: "num" }, clock(x.end_s - x.start_s))), // prettier-ignore
  );
  const table = el(
    "table",
    { class: "tl-tracks" },
    el("thead", {}, el("tr", {}, el("th", { class: "num" }, "#"), el("th", {}, "Title"),
                       el("th", { class: "num" }, "Start"), el("th", { class: "num" }, "Length"))), // prettier-ignore
    el("tbody", {}, ...rows),
    el("tfoot", {}, el("tr", {}, el("td", { colspan: 3, class: "muted" }, `${t.tracks.length} tracks`),
                       el("td", { class: "num" }, clock(total)))), // prettier-ignore
  );
  document.getElementById("tracklist").replaceChildren(head, table);
  renderFolder(t);
}

// The colour theme (theme.js applies it; it is this browser's, not the server's).
function setupTheme() {
  const select = document.getElementById("theme");
  const themes = window.livesplitterTheme;
  select.replaceChildren(...themes.THEMES.map((t) => el("option", { value: t.id }, t.name)));
  select.value = themes.get();
  select.addEventListener("change", () => themes.set(select.value));
  window.addEventListener("themechange", (e) => (select.value = e.detail.id)); // set in another tab
  const lite = document.getElementById("lite");
  lite.checked = themes.lite();
  lite.addEventListener("change", () => themes.setLite(lite.checked));
  window.addEventListener("litechange", (e) => (lite.checked = e.detail.on));
}

// Live albums in a folder of their own in the artist's (the Output folder section).
function setupLiveFolder() {
  const box = document.getElementById("live-folder");
  const name = document.getElementById("live-folder-name");
  const report = (text, error = false) => {
    const m = document.getElementById("live-folder-message");
    m.className = error ? "message small error" : "message small";
    m.textContent = text;
  };
  const enable = () => (name.disabled = !box.checked); // (the tree below shows where it goes)
  const show = (s) => {
    box.checked = s.live_folder;
    name.value = s.live_folder_name;
    enable();
  };
  const save = async () => {
    try {
      const saved = await put("/settings", { live_folder: box.checked, live_folder_name: name.value });
      show(saved);
      report(tracklistFor ? "" : "Saved: it applies from the next export."); // the tree shows it
      if (tracklistFor && tracklistPlan) showTracklist(tracklistFor, tracklistPlan); // its folder moved
    } catch (e) {
      report(e.message.replace(/^\d+: /, ""), true);
      get("/settings").then(show).catch(() => {});
    }
  };
  box.addEventListener("change", save);
  name.addEventListener("change", save);
  get("/settings").then(show).catch(() => {});
}

// The output folder as a tree: output_dir, the artist's folder, the album's, its files.
const FOLDER_STATE = {
  new: ["new", "a new folder"],
  replace: ["replaced", "this job's earlier export, replaced by the next one"],
  copy: ["copy", "the name is taken by another album: export adds \u201c (2)\u201d"],
};
function fileIcon(name) {
  if (name.endsWith(".jpg") || name.endsWith(".png")) return "🖼";
  if (name.endsWith(".cue") || name.endsWith(".json")) return "📄";
  return "🎵";
}

// Folders in the tree collapse (their toggle, or a click on the line): which ones is this
// browser's choice, kept across jobs by what each folder is ("root", "artist", "live",
// "album"), not by its depth: the live-albums folder moves the album a level down.
const TREE_KEY = "list.tree-collapsed-folders";
function collapsedFolders() {
  try {
    return new Set(JSON.parse(localStorage.getItem(TREE_KEY) || "[]"));
  } catch {
    return new Set();
  }
}

// Hide every line inside a collapsed folder (the lines are flat, each with its depth).
function applyCollapse(tree) {
  let hideBelow = Infinity; // lines deeper than this are inside a collapsed folder
  for (const li of tree.children) {
    const depth = Number(li.dataset.depth);
    if (depth <= hideBelow) hideBelow = Infinity;
    li.hidden = depth > hideBelow;
    if (li.hidden || li.dataset.folder === undefined) continue;
    const open = li.dataset.folder === "open";
    li.querySelector(".tree-toggle").setAttribute("aria-expanded", String(open));
    if (!open) hideBelow = depth;
  }
}

function toggleFolder(tree, li) {
  const open = li.dataset.folder !== "open";
  li.dataset.folder = open ? "open" : "shut";
  const shut = collapsedFolders();
  if (open) shut.delete(li.dataset.role);
  else shut.add(li.dataset.role);
  try {
    localStorage.setItem(TREE_KEY, JSON.stringify([...shut]));
  } catch {
    /* not kept: fine */
  }
  applyCollapse(tree);
}

function renderFolder(t) {
  const root = t.output_dir.replace(/\/+$/, "");
  const rest = t.folder.startsWith(`${root}/`) ? t.folder.slice(root.length + 1).split("/") : [t.folder];
  const [stateLabel, stateTitle] = FOLDER_STATE[t.folder_state];
  const shut = collapsedFolders();
  const line = (depth, icon, name, extra = null, cls = "") =>
    el("li", { class: `tree-line ${cls}`, style: `--depth: ${depth}`, "data-depth": depth, title: name },
       el("span", { class: "tree-icon", "aria-hidden": "true" }, icon), el("span", { class: "tree-name" }, name), extra); // prettier-ignore
  const folder = (depth, role, name, extra = null, cls = "") => {
    const li = line(depth, "📁", name, extra, `tree-folder ${cls}`);
    li.dataset.role = role;
    li.dataset.folder = shut.has(role) ? "shut" : "open";
    li.prepend(el("button", { type: "button", class: "tree-toggle", "aria-label": `Show or hide what is in ${name}` }));
    return li;
  };
  const items = [folder(0, "root", root, null, "tree-root")];
  rest.forEach((name, k) => {
    const last = k === rest.length - 1;
    const role = last ? "album" : k === 0 ? "artist" : "live"; // artist > (live albums) > album
    items.push(folder(k + 1, role, name,
      last ? el("span", { class: `chip tree-state ${t.folder_state}`, title: stateTitle }, stateLabel) : null)); // prettier-ignore
  });
  const depth = rest.length + 1;
  for (const f of t.files) items.push(line(depth, fileIcon(f), f));
  for (const f of t.leaving) {
    items.push(line(depth, fileIcon(f), f, el("span", { class: "chip tree-state gone", title: "there now; the next export removes it" }, "goes"), "tree-gone")); // prettier-ignore
  }
  const copy = el("button", { type: "button", class: "icon copy", title: `Copy: ${t.folder}`, "aria-label": "Copy the folder's path",
                              onclick: async (ev) => {
                                const ok = await copyText(t.folder);
                                showBubble(ev.currentTarget ?? copy, ok ? "Path copied" : "Couldn't copy", !ok);
                              } }); // prettier-ignore
  copy.innerHTML = COPY_ICON;
  const tree = el("ul", { class: "tree" }, ...items);
  tree.addEventListener("click", (ev) => {
    const li = ev.target.closest(".tree-folder");
    if (li && !ev.target.closest(".tree-state")) toggleFolder(tree, li);
  });
  applyCollapse(tree);
  document.getElementById("outfolder").replaceChildren(
    el("div", { class: "tree-head small muted" }, `${t.files.length} files`, copy),
    tree,
  );
}

// --- the dock: the open job's waveform at the bottom of the page --------------------

const DOCK_KEY = "list.dock-height"; // this browser's choice
const DOCK_MIN_PX = 150;
const DOCK_MAX = 0.7; // of the window's height
let dock = null; // { id, wave, editor } of the job in it

function dockEmpty(text) {
  const body = document.getElementById("dock-body");
  body.replaceChildren(el("p", { class: "dock-empty muted" }, text));
}

const swapDock = fader("dock-body");

function clearDock() {
  if (!dock) return;
  const { wave, editor } = dock;
  dock = null;
  try {
    editor.detachWave?.(); // its page may be gone already
  } catch {
    /* closed */
  }
  wave?.pause(); // quiet now; gone once faded out
  swapDock(() => {
    wave?.destroy();
    if (dock) return; // the next job's waveform is on its way: no "open a job" between
    dockEmpty("Open a job to see and play its waveform here.");
  });
}

// The open job's page asked for its waveform (it's ready for review). It is drawn in a
// holder of its own (the "Loading" note until then), so a waveform that arrives after
// its job closed takes only that with it when it goes.
async function mountDock(id, frame, detail) {
  clearDock();
  const editor = frame.contentWindow?.reviewEditor;
  if (!editor) return;
  const mine = { id, wave: null, editor };
  dock = mine;
  const holder = el("div", { class: "dock-wave" }, el("p", { class: "dock-empty muted" }, "Loading the waveform…"));
  await afterSlide();
  if (dock !== mine) return;
  await swapDock(() => {
    if (dock !== mine) return;
    document.getElementById("dock-body").replaceChildren(holder);
  });
  if (dock !== mine) return;
  try {
    const wave = await createWave(holder, { jobId: detail.jobId, duration: detail.duration, editor });
    if (dock !== mine) return wave.destroy(); // closed or switched meanwhile
    mine.wave = wave;
    editor.attachWave(wave);
    trace("waveform drawn");
  } catch (e) {
    if (dock === mine) dockEmpty(`Waveform unavailable: ${e.message}`);
  }
}

// The keyboard drives the docked waveform too (inside the job's row, its page does).
document.addEventListener("keydown", (e) => {
  if (!dock?.wave || e.target.closest?.("dialog")) return; // (handleKey leaves a focused button its keys)
  try {
    handleKey(e, dock.wave, dock.editor);
  } catch {
    clearDock(); // its page went away
  }
});

function setDockHeight(px) {
  const h = Math.round(Math.min(Math.max(px, DOCK_MIN_PX), window.innerHeight * DOCK_MAX));
  document.getElementById("dock").style.height = `${h}px`;
  return h;
}

// A line that is dragged (or moved with arrows) to resize: ``at(event)`` sets the size from
// where the pointer is and returns it, ``by(step)`` from an arrow key; ``save`` keeps it.
// A drag ends at pointerup, and also when the browser takes the pointer away (cancelled,
// the window left): the page is never left in its resizing state.
function makeGrip(grip, { bodyClass, at, by, steps, save }) {
  grip.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    grip.setPointerCapture(e.pointerId);
    document.body.classList.add(bodyClass);
    const move = (ev) => at(ev);
    const end = (ev) => {
      if (ev.type === "pointerup") save(at(ev));
      document.body.classList.remove(bodyClass);
      grip.removeEventListener("pointermove", move);
      for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) grip.removeEventListener(t, end);
    };
    grip.addEventListener("pointermove", move);
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) grip.addEventListener(t, end);
  });
  grip.addEventListener("keydown", (e) => {
    const step = steps[e.key];
    if (!step) return;
    e.preventDefault();
    e.stopPropagation(); // the arrows move the line here, not the waveform's playhead
    save(by(step));
  });
}

// localStorage, where it can be used: else the default, and the choice for this page only.
function stored(key) {
  try {
    return Number(localStorage.getItem(key)) || null;
  } catch {
    return null;
  }
}
function store(key, value) {
  try {
    localStorage.setItem(key, String(value));
  } catch {
    /* this page only */
  }
}

function setupDock() {
  const saved = stored(DOCK_KEY);
  if (saved) setDockHeight(saved);
  makeGrip(document.getElementById("dock-grip"), {
    bodyClass: "resizing",
    at: (ev) => setDockHeight(window.innerHeight - ev.clientY),
    by: (step) => setDockHeight(document.getElementById("dock").getBoundingClientRect().height + step),
    steps: { ArrowUp: 20, ArrowDown: -20 },
    save: (h) => store(DOCK_KEY, h),
  });
}

// The lines between the panes, dragged (or arrows): the adding pane's width (default: its
// box ending level with the logo's name), and the jobs' share of the rest. These are this
// browser's choices; no pane goes narrower than it can be used.
const SPLIT_KEY = "list.pane-split";
const DROP_KEY = "list.drop-width";
const JOBS_MIN_PX = 420;
const SIDE_MIN_PX = 260;
const DROP_MIN_PX = 160;
const DROP_MAX = 0.4; // of the window's width
let paneSplit = 0.75;
let dropWidth = 240;

const appMain = () => document.querySelector(".app-main");
const mainRect = () => appMain().getBoundingClientRect();

function setSplit(fraction) {
  const w = (mainRect().width || window.innerWidth) - dropWidth; // the jobs and the side pane's
  const lo = Math.min(JOBS_MIN_PX / w, 0.5);
  const hi = Math.max(1 - SIDE_MIN_PX / w, 0.5);
  const f = Math.min(Math.max(fraction, lo), hi);
  appMain().style.setProperty("--split", f.toFixed(4));
  document.getElementById("pane-grip").setAttribute("aria-valuenow", String(Math.round(f * 100)));
  return f;
}

function setDropWidth(px) {
  const w = mainRect().width || window.innerWidth;
  dropWidth = Math.round(Math.min(Math.max(px, DROP_MIN_PX), w * DROP_MAX));
  appMain().style.setProperty("--drop-w", `${dropWidth}px`);
  paneSplit = setSplit(paneSplit); // the minimums, in the width left
  return dropWidth;
}

// The default: the box (inset by the pane's padding) ends where "livesplitter" does.
function logoWidth() {
  const name = document.querySelector(".brand-head .brand");
  const inset = parseFloat(getComputedStyle(document.body).getPropertyValue("--line-inset")) || 14;
  return name.getBoundingClientRect().right - mainRect().left + inset;
}

function setupSplit() {
  paneSplit = stored(SPLIT_KEY) ?? paneSplit;
  setDropWidth(stored(DROP_KEY) ?? logoWidth());
  makeGrip(document.getElementById("drop-grip"), {
    bodyClass: "resizing-x",
    at: (ev) => setDropWidth(ev.clientX - mainRect().left),
    by: (step) => setDropWidth(dropWidth + step),
    steps: { ArrowLeft: -10, ArrowRight: 10 },
    save: (px) => store(DROP_KEY, px),
  });
  makeGrip(document.getElementById("pane-grip"), {
    bodyClass: "resizing-x",
    at: (ev) => setSplit((ev.clientX - mainRect().left - dropWidth) / (mainRect().width - dropWidth)),
    by: (step) => setSplit(paneSplit + step),
    steps: { ArrowLeft: -0.02, ArrowRight: 0.02 },
    save: (f) => {
      paneSplit = f;
      store(SPLIT_KEY, f);
    },
  });
  window.addEventListener("resize", () => setDropWidth(dropWidth)); // the limits, in a new width
}

window.addEventListener("hashchange", () => {
  const id = jobInHash(); // e.g. an upload's "added" link
  if (id && id !== openId) toggleJob(id);
});
window.addEventListener("beforeunload", (e) => {
  if (openDirty()) e.preventDefault();
});

// --- the table ----------------------------------------------------------------------

function rows(job) {
  const main = row(job);
  const out = [main];
  if (job.progress) {
    out.push(el("tr", { class: "clickable progress-row", onclick: () => toggleJob(job.id) },
                el("td", { colspan: 8 }, progressView(job.progress)))); // prettier-ignore
  }
  if (job.id === openId) out.push(reviewRow(job.id));
  else if (closingRow?.dataset.id === job.id) out.push(closingRow);
  return out;
}

// Puts ``nodes`` in ``parent`` in order without ever detaching the open job's row.
function reconcile(parent, nodes) {
  const keep = new Set(nodes);
  for (const child of [...parent.children]) if (!keep.has(child)) child.remove();
  nodes.forEach((node, i) => {
    if (parent.children[i] !== node) parent.insertBefore(node, parent.children[i] ?? null);
  });
}

function render(jobs) {
  if (openId !== null && !jobs.some((j) => j.id === openId) && jobs.length) {
    clearDock();
    clearTracklist();
    openId = null; // deleted meanwhile
    openRow = null;
  }
  reconcile(document.getElementById("jobs"), jobs.flatMap(rows));
}

function row(job) {
  const toggle = () => toggleJob(job.id);
  const isOpen = job.id === openId;
  const conf = job.min_confidence;
  const artist = el("a", { href: `/review/${job.id}`, class: "artist", title: "Open (Ctrl+click: on its own page)" },
                    job.artist || "—"); // prettier-ignore
  artist.addEventListener("click", (ev) => {
    if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) {
      ev.stopPropagation(); // a new tab: the browser's own way
      return;
    }
    ev.preventDefault(); // the row's click toggles it
  });
  return el(
    "tr",
    { class: isOpen ? "clickable open" : "clickable", onclick: toggle, title: job.error || "",
      onpointerenter: () => preloadCover(job), onfocusin: () => preloadCover(job),
      "data-job": job.id, "aria-expanded": String(isOpen) }, // prettier-ignore
    el("td", { class: "status" }, el("span", { class: "chevron", "aria-hidden": "true" }, "▸"),
       el("span", { class: `chip status-${job.status}` }, statusText(job))), // prettier-ignore
    el("td", {}, artist),
    el("td", {}, job.date || "—"),
    el("td", { class: "num" }, job.n_segments ? String(job.n_segments) : "—"),
    el(
      "td",
      { class: "num" },
      conf === null ? "—" : el("span", { class: `conf ${confidenceLevel(conf)}` }, conf.toFixed(2)),
    ),
    linkCell(job),
    el("td", { class: "wide small muted" }, new Date(job.updated_at).toLocaleString()),
    el("td", { class: "trash-col" }, trashButton(job)), // at the row's far right
  );
}

async function refresh() {
  try {
    const [jobs, health] = await Promise.all([get("/jobs"), get("/health")]);
    lastJobs = jobs;
    const json = JSON.stringify(jobs);
    if (json !== shownJson) {
      // (a rebuild under the pointer flickers and drops a click in progress)
      const first = shownJson === null;
      render(jobs);
      shownJson = json;
      if (first) idle(() => jobs.slice(0, PRELOAD_JOBS).forEach(preloadCover));
      if (first && openId !== null) {
        document.querySelector(`tr[data-job="${CSS.escape(openId)}"]`)?.scrollIntoView({ block: "start" });
      }
    }
    anyRunning = jobs.some((j) => j.progress);
    document.getElementById("empty").hidden = jobs.length > 0;
    // nothing to say while the worker runs; it stopping leaves jobs queued, so that is said
    showHealth(health.worker === false ? "worker stopped: queued jobs wait (restart the container)" : "");
  } catch (e) {
    showHealth(`offline: ${e.message}`); // the next poll tries again
  }
}

function showHealth(problem) {
  const h = document.getElementById("health");
  h.textContent = problem;
  h.hidden = !problem;
}

async function loop() {
  await refresh();
  setTimeout(loop, anyRunning ? POLL_BUSY_MS : POLL_MS); // cheap: one small query
}

async function loadSettings() {
  const s = await get("/settings");
  const v = s.auto_export_min_confidence;
  document.getElementById("threshold").value = v === null ? "" : String(v);
}

document.getElementById("settings").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const msg = document.getElementById("settings-message");
  const raw = document.getElementById("threshold").value.trim();
  try {
    const saved = await put("/settings", {
      auto_export_min_confidence: raw === "" ? null : Number(raw),
    });
    const v = saved.auto_export_min_confidence;
    msg.className = "message small";
    msg.textContent =
      v === null ? "Saved: every job waits for review." : `Saved: auto-export at ${v} and above.`;
  } catch (e) {
    msg.className = "message small error";
    msg.textContent = e.message;
  }
});

setupAdd(refresh);
setupSources();
setupSetlistKey();
setupDock();
setupSplit();
document.getElementById("open-settings").addEventListener("click", () =>
  document.getElementById("settings-dialog").showModal(),
);
const folderMessage = (text, error = false) => {
  const m = document.getElementById("folders-message");
  m.className = error ? "message small error" : "message small";
  m.textContent = text;
};
setupFolder("input", "choose-input", "input-dir", folderMessage);
setupFolder("output", "choose-output", "output-dir", folderMessage);
setupLiveFolder();
setupTheme();
loop();
loadSettings().catch(() => {});
