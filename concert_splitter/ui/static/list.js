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
import { confidenceLevel } from "./plan.js";
import { progressView } from "./progress.js";
import { setupSources } from "./sources.js";

const POLL_MS = 4000;
const POLL_BUSY_MS = 1500; // while a job runs, so its progress reads as live
let anyRunning = false;
let shownJson = null; // the jobs the table shows: rebuilt only when they change
let lastJobs = [];
let openId = jobInHash(); // the job shown in place
let openRow = null; // its row with the review page in it
let closingRow = null; // the previous one, while it slides shut
const MIN_FRAME_PX = 200;
const LOADING_PX = 240; // the height it opens to while its page loads
const SLIDE_MS = 320; // as .review-wrap's transition (and a fallback when there's none)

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
// covers) and its log. Exported albums and the original recording stay (DELETE /jobs).
async function deleteJob(job, row) {
  const name = job.artist ? `${job.artist}${job.date ? ` (${job.date})` : ""}` : "this job";
  const ok = confirm(
    `Delete ${name}?\n\nIts plan, analysis files and log are removed and it leaves the job list. ` +
      "Exported albums and the original recording are kept.",
  );
  if (!ok) return;
  try {
    await del(`/jobs/${encodeURIComponent(job.id)}`);
  } catch (e) {
    alert(`Not deleted: ${e.message}`);
    return;
  }
  if (openId === job.id) {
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
  if (!main) return;
  const resize = () => {
    const px = Math.max(MIN_FRAME_PX, Math.ceil(main.getBoundingClientRect().height));
    frame.style.height = `${px}px`;
    if (!wrap.classList.contains("closing")) wrap.style.height = `${px}px`;
  };
  new ResizeObserver(resize).observe(main);
  resize();
}

// The job's cover art, blurred, behind its page: the page says which (its Cover art
// menu, live) with a "cover" event on the iframe; null: none.
function setBackdrop(backdrop, src) {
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

function reviewRow(id) {
  if (openRow?.dataset.id === id) return openRow;
  const frame = el("iframe", { src: `/review/${encodeURIComponent(id)}?embed`, class: "review-frame",
                               title: "Review this job" }); // prettier-ignore
  const backdrop = el("div", { class: "backdrop", "aria-hidden": "true" });
  const wrap = el("div", { class: "review-wrap" }, backdrop, frame);
  frame.addEventListener("load", () => fit(frame, wrap));
  frame.addEventListener("cover", (e) => setBackdrop(backdrop, e.detail));
  openRow = el("tr", { class: "review-row", "data-id": id }, el("td", { colspan: 7 }, wrap));
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (!wrap.style.height) wrap.style.height = `${LOADING_PX}px`; // slide open while it loads
  })); // prettier-ignore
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
  wrap.addEventListener("transitionend", (e) => e.propertyName === "height" && done(), { once: true });
  setTimeout(done, SLIDE_MS + 100); // no transition (reduced motion): still goes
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
  openId = null;
  openRow = null;
  history.replaceState(null, "", location.pathname + location.search);
  if (row?.isConnected) slideShut(row);
  render(lastJobs);
  return true;
}

function toggleJob(id) {
  if (openId === id) return closeJob();
  if (!closeJob()) return false;
  openId = id;
  history.replaceState(null, "", `#job=${encodeURIComponent(id)}`);
  render(lastJobs);
  document.querySelector(`tr[data-job="${CSS.escape(id)}"]`)?.scrollIntoView({ block: "start", behavior: "smooth" });
  return true;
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
                el("td", { colspan: 7 }, progressView(job.progress)))); // prettier-ignore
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
    openId = null; // deleted meanwhile
    openRow = null;
  }
  reconcile(document.getElementById("jobs"), jobs.flatMap(rows));
}

function row(job) {
  const toggle = () => toggleJob(job.id);
  const isOpen = job.id === openId;
  const conf = job.min_confidence;
  const artist = el("a", { href: `/review/${job.id}`, title: "Open (Ctrl+click: on its own page)" },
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
      "data-job": job.id, "aria-expanded": String(isOpen) }, // prettier-ignore
    el("td", { class: "status" }, el("span", { class: "chevron", "aria-hidden": "true" }, "▸"),
       el("span", { class: `chip status-${job.status}` }, statusText(job)), trashButton(job)), // prettier-ignore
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
      if (first && openId !== null) {
        document.querySelector(`tr[data-job="${CSS.escape(openId)}"]`)?.scrollIntoView({ block: "start" });
      }
    }
    anyRunning = jobs.some((j) => j.progress);
    document.getElementById("empty").hidden = jobs.length > 0;
    document.getElementById("health").textContent =
      `${health.pending} pending` + (health.current ? " · working" : "") +
      (health.worker === false ? " · worker stopped" : "");
  } catch (e) {
    document.getElementById("health").textContent = `offline (${e.message})`;
  }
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
const folderMessage = (text, error = false) => {
  const m = document.getElementById("folders-message");
  m.className = error ? "message small error" : "message small";
  m.textContent = text;
};
setupFolder("input", "choose-input", "input-dir", folderMessage);
setupFolder("output", "choose-output", "output-dir", folderMessage);
loop();
loadSettings().catch(() => {});
