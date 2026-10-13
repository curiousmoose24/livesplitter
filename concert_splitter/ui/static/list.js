// Job list, the "Add a recording" box and the auto-export setting.

import { setupAdd } from "./add.js";
import { el, get, put, statusText } from "./api.js";
import { confidenceLevel } from "./plan.js";
import { progressView } from "./progress.js";
import { setupSources } from "./sources.js";

const POLL_MS = 4000;
const POLL_BUSY_MS = 1500; // while a job runs, so its progress reads as live
let anyRunning = false;
let shownJson = null; // the jobs the table shows: rebuilt only when they change

function sourceName(source) {
  return source.split(/[\\/]/).filter(Boolean).pop() || source;
}

function rows(job) {
  const main = row(job);
  if (!job.progress) return [main];
  const open = () => (location.href = `/review/${job.id}`);
  const detail = el(
    "tr",
    { class: "clickable progress-row", onclick: open },
    el("td", { colspan: 7 }, progressView(job.progress)),
  );
  return [main, detail];
}

function row(job) {
  const open = () => (location.href = `/review/${job.id}`);
  const conf = job.min_confidence;
  return el(
    "tr",
    { class: "clickable", onclick: open, title: job.error || "" },
    el("td", {}, el("span", { class: `chip status-${job.status}` }, statusText(job))),
    el("td", {}, el("a", { href: `/review/${job.id}` }, job.artist || "—")),
    el("td", {}, job.date || "—"),
    el("td", { class: "num" }, job.n_segments ? String(job.n_segments) : "—"),
    el(
      "td",
      { class: "num" },
      conf === null ? "—" : el("span", { class: `conf ${confidenceLevel(conf)}` }, conf.toFixed(2)),
    ),
    el("td", { class: "wide source small" }, sourceName(job.source)),
    el("td", { class: "wide small muted" }, new Date(job.updated_at).toLocaleString()),
  );
}

async function refresh() {
  try {
    const [jobs, health] = await Promise.all([get("/jobs"), get("/health")]);
    const json = JSON.stringify(jobs);
    if (json !== shownJson) {
      // (a rebuild under the pointer flickers and drops a click in progress)
      document.getElementById("jobs").replaceChildren(...jobs.flatMap(rows));
      shownJson = json;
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
loop();
loadSettings().catch(() => {});
