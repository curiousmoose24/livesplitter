// Review page: the plan's edits, save / export / re-run, and the waveform (wave.js).
//
// On its own page the waveform is in the page. Inside a job's row on the job list
// (?embed) it is in the list's dock instead: this page asks for it ("wave-wanted" on its
// iframe) and the list hands it over (reviewEditor.attachWave), driving it from here.

import { createWave, handleKey } from "./wave.js";

import { busy, el, get, post, statusText } from "./api.js";
import { showFiles } from "./files.js";
import { setupFormat } from "./format.js";
import { setupFolder } from "./folders.js";
import { progressView } from "./progress.js";
import {
  MIN_SEGMENT_S,
  banterGroups,
  inSong,
  setDeletedMany,
  setTalk,
  setApplause,
  clock,
  confidenceLevel,
  cutTimes,
  isFromBanter,
  isUnlabeled,
  mergeWithNext,
  moveCut,
  segmentAt,
  setAlbum,
  setCover,
  setDeleted,
  setKind,
  setTitle,
  setlistTitles,
  splitAt,
  trackNumbers,
  validate,
} from "./plan.js";

const POLL_MS = 1500; // while the job runs: its progress reads as live
const CHECK_S = 5; // "check cut" plays this much either side
// A track's tint on the waveform, by confidence: the theme's colours (style.css tokens),
// resolved by the browser where the regions are drawn, so a new theme recolours them.
const tint = (token, pct) => `color-mix(in srgb, var(${token}) ${pct}%, transparent)`;
const COLORS = { high: tint("--high", 22), mid: tint("--mid", 28), low: tint("--low", 28) };
const DELETED_COLOR = tint("--muted", 18); // a deleted track: not exported
const ALBUM_FIELDS = ["artist", "date", "venue_intro", "venue", "city"];
const EMBED = document.documentElement.classList.contains("embed");
const START_COVER = new URLSearchParams(location.search).get("cover"); // the list preloaded it

const jobId = decodeURIComponent(location.pathname.split("/").filter(Boolean).pop());
const $ = (id) => document.getElementById(id);

let job = null; // the API's JobDetail
let plan = null; // the plan being edited
let savedJson = null; // the plan as last saved / loaded, to know if there are edits
let loadedTitles = null; // song titles as loaded: a re-run sends titles only if edited
let history = []; // undo stack of earlier plans
let dragBase = null; // the plan when the current drag started (one undo step per drag)
let wave = null; // wave.js's waveform: in this page, or the job list's dock
let waveAsked = false;
let duration = 0;
let polling = false;
let currentRow = -1; // the highlighted segment (timeupdate fires every frame)

// --- messages and state -------------------------------------------------------------

// Clear the message line only if it still says ``text`` (a newer message stays).
function unsay(text) {
  if ($("message").textContent === text) say("");
}

function say(text, error = false) {
  $("message").textContent = text;
  $("message").className = `message small${error ? " error" : ""}`;
}

const isDirty = () => plan !== null && JSON.stringify(plan) !== savedJson;
window.reviewIsDirty = isDirty; // the job list asks before closing this page's row

function updateDirty() {
  $("dirty").textContent = isDirty() ? "· unsaved changes" : "";
  wave?.setUndo(history.length > 0);
  // in a job's row: the list shows what export would write for this plan (every edit)
  if (plan) window.frameElement?.dispatchEvent(new CustomEvent("plan", { detail: JSON.stringify(plan) }));
}

function showJob() {
  const p = job.plan?.priors;
  const title = [p?.artist, p?.date].filter(Boolean).join(" – ") || "Review";
  $("heading").textContent = title;
  document.title = `${title} – livesplitter`;
  $("status").textContent = statusText(job);
  $("status").className = `chip status-${job.status}`;
  $("progress").hidden = !job.progress;
  if (job.progress && $("message").textContent.startsWith("Waiting")) say("");
  $("progress").replaceChildren(...(job.progress ? [progressView(job.progress)] : []));
  $("editor").disabled = busy(job) || plan === null;
  $("export").disabled = job.plan === null;
}

function setPlan(newPlan) {
  plan = newPlan;
  statsOpen.clear(); // another plan (loaded, re-run): its cuts are others
  savedJson = JSON.stringify(plan);
  loadedTitles = JSON.stringify(setlistTitles(plan));
  history = [];
  fillAlbum();
  render();
}

// Every edit goes through here: one undo step each.
function commit(newPlan, { list = true } = {}) {
  if (!newPlan || newPlan === plan) return false;
  history.push(plan);
  plan = newPlan;
  if (list) render();
  else {
    syncRegions();
    updateDirty();
  }
  return true;
}

function undo() {
  if (!history.length) return;
  plan = history.pop();
  fillAlbum();
  render();
}

function render() {
  syncRegions();
  renderList();
  updateDirty();
}

// --- album fields -------------------------------------------------------------------

function fillAlbum() {
  for (const k of ALBUM_FIELDS) $(k).value = plan.priors[k] || "";
  showCover();
}

// --- cover art ----------------------------------------------------------------------

let covers = null; // GET /jobs/{id}/covers: what this job can have
let coverVersion = 0; // a new upload or lookup: the preview must not come from cache

// (before /covers answers, the cover the job list passed: no flash of "none")
const coverChoice = () =>
  plan.cover ?? (covers ? (covers.thumbnail ? "thumbnail" : "none") : (START_COVER ?? "none"));

// What the chosen cover is (which album, from where): the menu's and the picture's hover text.
function coverNote(choice) {
  if (choice === "none") return "No cover art: the tracks get none.";
  if (choice === "thumbnail") return "The video's thumbnail, squared.";
  if (choice === "thumbnail_wide") return "The video's thumbnail as wide as it is (players may crop it square).";
  if (choice === "file") return "Your picture, squared.";
  const a = covers?.album;
  if (!a) return "";
  const year = a.date ? ` (${a.date.slice(0, 4)})` : "";
  const what = a.kind === "live" ? "Live release of this show" : "Studio album";
  const songs = a.kind === "studio" ? ` · ${a.songs} of ${a.of} songs are on it` : "";
  const from = { apple: "Apple Music", digital: "its digital release on MusicBrainz" }[a.source]
    ?? "the Cover Art Archive";
  return `${what}: ${a.title}${year}${songs}. Cover from ${from}.`;
}

function showCover() {
  if (!plan) return;
  const choice = coverChoice();
  for (const [value, shape] of [["thumbnail", "square"], ["thumbnail_wide", "16:9"]]) {
    const thumb = $("cover").querySelector(`option[value="${value}"]`);
    thumb.disabled = covers !== null && !covers.thumbnail && choice !== value;
    thumb.textContent = `Thumbnail (${thumb.disabled ? "none for this source" : shape})`;
  }
  $("cover").value = choice;
  const img = $("cover-img");
  img.hidden = choice === "none";
  img.classList.toggle("wide", choice === "thumbnail_wide");
  if (!img.hidden) img.src = `/jobs/${jobId}/cover/${choice}.jpg?v=${coverVersion}`;
  $("cover").title = img.title = coverNote(choice);
  tellBackdrop(img.hidden ? null : img.src);
}

// Inside a job's row on the job list: that row shows this cover, blurred, behind the page,
// and this page draws it too, under its glass panels (which can only frost what is in
// their own page). Crossfaded once the picture has loaded; none: the plain wash.
function tellBackdrop(src) {
  src = src ? new URL(src, location.href).href : null; // one spelling: no needless re-fade
  window.frameElement?.dispatchEvent(new CustomEvent("cover", { detail: src }));
  if (!EMBED) return;
  const bg = $("glass-bg");
  if (bg.dataset.src === (src ?? "")) return;
  bg.dataset.src = src ?? "";
  bg.classList.remove("shown");
  if (!src) return;
  const img = new Image();
  img.onload = () => {
    if (bg.dataset.src !== src) return; // changed meanwhile
    bg.style.setProperty("--glass-cover", `url("${src}")`);
    bg.classList.add("shown");
  };
  img.src = src;
}

// An album cover looked up before streaming covers (no ``source``): a scan, maybe.
const staleAlbum = () => covers?.album && !covers.album.source;

async function findAlbum() {
  covers = { ...covers, album: await post(`/jobs/${jobId}/cover/album`, plan.priors) };
  coverVersion += 1;
}

async function loadCovers() {
  try {
    covers = await get(`/jobs/${jobId}/covers`);
  } catch {
    covers = null; // not analyzed yet
  }
  showCover();
  if (plan?.cover === "album" && staleAlbum()) {
    try {
      await findAlbum(); // the streaming service's cover instead (the choice stays "album")
      showCover();
    } catch {
      /* keep the one there is */
    }
  }
}

$("cover-img").addEventListener("error", () => {
  $("cover-img").hidden = true; // e.g. a choice from the API whose file is gone
  tellBackdrop(null);
});

$("cover").addEventListener("change", async () => {
  const want = $("cover").value;
  if (want === "file") {
    $("cover").value = coverChoice(); // until a picture is actually chosen
    $("cover-file").click();
    return;
  }
  // the one found before, unless the artist has been edited since (or it's an old lookup)
  if (want === "album" && (covers?.album?.artist !== plan.priors.artist || staleAlbum())) {
    const looking = "Looking for the album on MusicBrainz and Apple Music…";
    say(looking);
    try {
      await findAlbum();
      unsay(looking);
    } catch (e) {
      say(e.status === 404 ? "No album cover found on MusicBrainz for this artist and setlist."
                           : `Album cover lookup failed: ${e.message}`, true); // prettier-ignore
      showCover(); // back to the current choice
      return;
    }
  }
  commit(setCover(plan, want), { list: false });
  showCover();
});

$("cover-file").addEventListener("change", async () => {
  const file = $("cover-file").files[0];
  $("cover-file").value = "";
  if (!file) return;
  const uploading = `Uploading ${file.name}…`;
  say(uploading);
  try {
    const res = await fetch(`/jobs/${jobId}/cover/file`, {
      method: "PUT", body: file, headers: { "Content-Type": "application/octet-stream" },
    }); // prettier-ignore
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    covers = await res.json();
    coverVersion += 1;
    unsay(uploading);
  } catch (e) {
    say(`Picture not used: ${e.message}`, true);
    showCover();
    return;
  }
  commit(setCover(plan, "file"), { list: false }); // no-op if "file" already: a new picture
  showCover();
});

for (const k of ALBUM_FIELDS) {
  $(k).addEventListener("change", () => commit(setAlbum(plan, { [k]: $(k).value }), { list: false }));
}

// --- waveform -----------------------------------------------------------------------

async function ensureWave() {
  if (wave || waveAsked) return;
  waveAsked = true;
  if (EMBED) {
    // the job list docks it at the bottom of its page and calls reviewEditor.attachWave
    window.frameElement?.dispatchEvent(new CustomEvent("wave-wanted",
      { detail: { jobId, duration: job.duration_s } })); // prettier-ignore
    return;
  }
  try {
    attachWave(await createWave($("wave-home"), { jobId, duration: job.duration_s, editor }));
  } catch (e) {
    waveAsked = false;
    say(`Waveform unavailable: ${e.message}`, true);
  }
}

function attachWave(w) {
  wave = w;
  duration = w.duration;
  syncRegions();
  updateDirty();
  onTime(w.now());
}

function detachWave() {
  wave = null; // the job list closed its dock
  waveAsked = false;
}

function cutTooltip(i) {
  const b = plan.boundaries[i - 1];
  return `Cut at ${clock(b.time_s, 1)} · confidence ${b.confidence.toFixed(2)}\n${
    b.reasons.join("\n") || "no reasons recorded"}`;
}

const regionColor = (s) => (s.skip ? DELETED_COLOR : COLORS[confidenceLevel(s.confidence)]);

// Regions mirror the plan.
function syncRegions() {
  if (!wave || !plan) return;
  wave.setRegions(plan.segments.map((s, i) => ({
    start: s.start_s, end: s.end_s, color: regionColor(s),
    label: s.title ? `${i + 1} · ${s.title}` : String(i + 1),
    tooltip: i > 0 ? cutTooltip(i) : "", minLength: MIN_SEGMENT_S,
  }))); // prettier-ignore
}

// A dragged edge is a cut: move it in the plan (which moves the neighbour too).
// The recording's own start and end are no cuts. The plugin still reports a press on
// them that moved a pixel ("update-end" ignores resizeStart/resizeEnd); acting on that
// threw inside the plugin, which then reported it on every redraw and froze the page.
function onDrag(i, side, t, done) {
  const cut = side === "start" ? i : i + 1;
  const isCut = (side === "start" || side === "end") && cut >= 1 && cut < plan?.segments.length;
  if ($("editor").disabled || !plan || !isCut) {
    if (done) syncRegions();
    return;
  }
  if (dragBase === null) dragBase = plan;
  plan = moveCut(dragBase, cut, t);
  syncRegions();
  if (done) {
    if (plan !== dragBase) history.push(dragBase);
    dragBase = null;
    renderList();
    updateDirty();
  }
}

function onTime(t) {
  if (!plan) return;
  const i = segmentAt(plan, t);
  if (i === currentRow) return;
  document.querySelector(`.segment[data-i="${currentRow}"]`)?.classList.remove("current");
  document.querySelector(`.segment[data-i="${i}"]`)?.classList.add("current");
  currentRow = i;
}

// --- transport (the toolbar's edits; play, seek, zoom and follow are wave.js's) ----------

const now = () => (wave ? wave.now() : 0);

function jump(direction) {
  if (!wave) return;
  const t = now();
  const cuts = cutTimes(plan);
  const target =
    direction < 0 ? cuts.filter((c) => c < t - 0.25).pop() : cuts.find((c) => c > t + 0.01);
  if (target !== undefined) wave.setTime(target);
}

function checkCut(t) {
  if (!wave) return;
  const cuts = cutTimes(plan);
  if (t === undefined) {
    if (!cuts.length) return;
    const here = now();
    t = cuts.reduce((a, b) => (Math.abs(b - here) < Math.abs(a - here) ? b : a));
  }
  wave.play(Math.max(0, t - CHECK_S), Math.min(duration, t + CHECK_S));
}

function split() {
  if (!plan || !commit(splitAt(plan, now()))) {
    say(`Can't split within ${MIN_SEGMENT_S} s of a cut or the ends.`, true);
  }
}

// What wave.js (here, or in the job list's dock) calls; see wave.js.
const editor = {
  onDrag, onTime, jump, checkCut, split, undo, attachWave, detachWave,
  disabled: () => $("editor").disabled || plan === null,
}; // prettier-ignore
window.reviewEditor = editor;

document.addEventListener("keydown", (e) => handleKey(e, wave, editor));

// --- segment list -------------------------------------------------------------------

// Cuts whose stats are open, by where the cut is (its number changes with a split or merge
// before it): they stay open when the list is drawn again, and follow a nudged cut.
const statsOpen = new Set();
const cutKey = (t) => t.toFixed(2);

// Move cut ``i`` (at ``t``) by ``d`` s; its stats, if open, stay open on it.
function nudgeCut(i, t, d) {
  const next = moveCut(plan, i, t + d);
  if (next && next !== plan && statsOpen.delete(cutKey(t))) {
    statsOpen.add(cutKey(next.boundaries[i - 1].time_s));
  }
  commit(next);
}

function cutRow(i) {
  const b = plan.boundaries[i - 1];
  const t = b.time_s;
  // why the cut is there (gap, novelty, energy dip…): behind a button, one per line
  const key = cutKey(t);
  const stats = el("ul", { class: "cut-stats", id: `cut-stats-${i}`, hidden: !statsOpen.has(key) },
                   ...(b.reasons.length ? b.reasons : ["no reasons recorded"]).map((x) => el("li", {}, x))); // prettier-ignore
  const statsButton = el("button", {
    type: "button", class: "stats-toggle", title: "why the cut is here",
    "aria-expanded": String(statsOpen.has(key)), "aria-controls": stats.id,
    onclick: () => {
      const open = stats.hidden;
      stats.hidden = !open;
      statsButton.setAttribute("aria-expanded", String(open));
      if (open) statsOpen.add(key);
      else statsOpen.delete(key);
    },
  }, "Stats"); // prettier-ignore
  const nudge = (d) =>
    el("button", { type: "button", title: `move the cut ${d > 0 ? "+" : ""}${d} s`,
                   onclick: () => nudgeCut(i, t, d) },
       `${d > 0 ? "+" : "−"}${Math.abs(d)}`); // prettier-ignore
  return el(
    "li",
    { class: "cut", "data-cut": i },
    el("span", { class: "when" }, `✂ ${clock(t, 1)}`),
    el("span", { class: `conf ${confidenceLevel(b.confidence)}` }, b.confidence.toFixed(2)),
    statsButton,
    el("span", { class: "spacer" }),
    nudge(-1), nudge(-0.1), nudge(0.1), nudge(1),
    el("button", { type: "button", title: "play 5 s either side", onclick: () => checkCut(t) },
       "◀▶ Check"), // prettier-ignore
    stats,
  );
}

function segmentRow(s, i, n, number) {
  const level = confidenceLevel(s.confidence);
  const joined = inSong(plan, i); // talk or applause exported inside a song's track
  const title = el("input", { value: s.title, "aria-label": `title of track ${i + 1}` });
  title.addEventListener("change", () => {
    if (commit(setTitle(plan, i, title.value), { list: false })) updateRow(i);
  });
  const kind = el(
    "select",
    { class: "kind", "aria-label": `kind of track ${i + 1}` },
    el("option", { value: "song", selected: s.kind === "song" }, "song"),
    el("option", { value: "banter", selected: s.kind === "banter" }, "banter"),
    el("option", { value: "applause", selected: s.kind === "applause" }, "applause"),
  );
  // a kind change renumbers the "Track NN" songs after it: rebuild the list
  kind.addEventListener("change", () => commit(setKind(plan, i, kind.value)));
  const remove = s.skip
    ? el("button", { type: "button", title: "export this track again",
                     onclick: () => commit(setDeleted(plan, i, false)) }, "Restore")
    : el("button", { type: "button", class: "danger", title: "leave this track out of the export",
                     onclick: () => commit(setDeleted(plan, i, true)) }, "Delete"); // prettier-ignore
  return el(
    "li",
    { class: s.skip ? "segment deleted" : "segment", "data-i": i },
    el("span", { class: `bar ${level}`, title: `confidence ${s.confidence.toFixed(2)}` }),
    el("span", { class: "no", title: s.skip ? "deleted: not exported"
                                 : joined ? `part of track ${number}` : `track ${number}` },
       s.skip ? "—" : joined ? "↳" : String(number)), // prettier-ignore
    el(
      "div",
      { class: "title-cell" },
      title,
      el(
        "div",
        { class: "meta" },
        el("span", {}, `${clock(s.start_s)}–${clock(s.end_s)} (${clock(s.end_s - s.start_s)})`),
        isUnlabeled(s) && el("span", { class: "chip unlabeled" }, "Unlabeled"),
        isFromBanter(s) &&
          el("span", { class: "chip unlabeled", title: "the band announced it: check it" },
             "From banter"), // prettier-ignore
        s.skip && el("span", { class: "chip deleted" }, "Deleted: not exported"),
        joined && el("span", { class: "chip joined" }, `Part of track ${number}`),
      ),
    ),
    kind,
    el(
      "div",
      { class: "tools" },
      el("button", { type: "button", title: "play from the start", onclick: () => wave?.play(s.start_s) }, "▶"),
      i < n - 1 &&
        el("button", { type: "button", title: "merge with the next track",
                       onclick: () => commit(mergeWithNext(plan, i)) }, "Merge ↓"), // prettier-ignore
      remove,
    ),
  );
}

// After a title edit: update the row's chip and colour without rebuilding the list
// (rebuilding would steal focus from the next field).
function updateRow(i) {
  const row = document.querySelector(`.segment[data-i="${i}"]`);
  const s = plan.segments[i];
  row.querySelector(".chip.unlabeled")?.remove();
  row.querySelector(".bar").className = `bar ${confidenceLevel(s.confidence)}`;
}

// "Delete intro" / "Delete banter" / "Delete outro": every track of the group at once.
// Restore when all of it is deleted already; disabled when the plan has none.
const BULK = {
  intro: { id: "delete-intro", name: "intro", what: "the talk before the first song" },
  banter: { id: "delete-banter", name: "banter", what: "every banter track between songs" },
  outro: { id: "delete-outro", name: "outro", what: "the talk after the last song" },
};

function renderBulk() {
  const groups = banterGroups(plan);
  // all of it: the intro, every banter, the outro (only the songs are exported)
  const extras = [...groups.intro, ...groups.banter, ...groups.outro];
  const allGone = extras.length > 0 && extras.every((i) => plan.segments[i].skip);
  const all = $("delete-extras");
  all.textContent = allGone ? "Restore all" : "All extras"; // beside the "Delete" square
  all.className = allGone ? "" : "danger";
  all.disabled = extras.length === 0;
  all.title = extras.length
    ? `${allGone ? "Export" : "Leave out of the export"} the intro, banter and outro (${extras.length} tracks)`
    : "No intro, banter or outro in this plan";
  all.onclick = () => commit(setDeletedMany(plan, extras, !allGone));
  for (const [group, b] of Object.entries(BULK)) {
    const idx = groups[group];
    const restore = idx.length > 0 && idx.every((i) => plan.segments[i].skip);
    const button = $(b.id);
    button.textContent = restore ? `Restore ${b.name}` : b.name[0].toUpperCase() + b.name.slice(1);
    button.className = restore ? "" : "danger";
    button.disabled = idx.length === 0;
    const n = idx.length > 1 ? ` (${idx.length} tracks)` : "";
    button.title = idx.length
      ? `${restore ? "Export" : "Leave out of the export"} ${b.what}${n}`
      : `No ${b.name} in this plan`;
    button.onclick = () => commit(setDeletedMany(plan, idx, !restore));
  }
}

// "Talk in songs" / "Talk as own tracks": one of the two is pressed.
function renderTalk() {
  const mode = plan.talk ?? "separate";
  const talk = plan.segments.some((s) => s.kind === "banter");
  for (const [id, value] of [["talk-in-songs", "in_songs"], ["talk-separate", "separate"]]) {
    const button = $(id);
    button.setAttribute("aria-pressed", String(mode === value));
    button.disabled = !talk;
    button.onclick = () => commit(setTalk(plan, value));
  }
}

// "Applause in songs" / "Applause as own tracks": as talk.
function renderApplause() {
  const mode = plan.applause ?? "in_songs";
  const any = plan.segments.some((s) => s.kind === "applause");
  for (const [id, value] of [["applause-in-songs", "in_songs"], ["applause-separate", "separate"]]) {
    const button = $(id);
    button.setAttribute("aria-pressed", String(mode === value));
    button.disabled = !any;
    button.onclick = () => commit(setApplause(plan, value));
  }
}

function renderList() {
  renderBulk();
  renderTalk();
  renderApplause();
  const n = plan.segments.length;
  const numbers = trackNumbers(plan);
  const items = [];
  plan.segments.forEach((s, i) => {
    if (i > 0) items.push(cutRow(i));
    items.push(segmentRow(s, i, n, numbers[i]));
  });
  $("segments").replaceChildren(...items);
  currentRow = -1; // new rows: highlight again
  onTime(now());
}

// --- save / export / re-run ---------------------------------------------------------

async function save() {
  // the job's decoded length: the waveform's may not have loaded (or failed to)
  const problems = validate(plan, job?.duration_s ?? (duration || undefined));
  if (problems.length) {
    say(problems.join("; "), true);
    return false;
  }
  try {
    job = await post(`/jobs/${jobId}/plan`, plan);
  } catch (e) {
    say(`Not saved: ${e.message}`, true);
    return false;
  }
  savedJson = JSON.stringify(plan);
  showJob();
  updateDirty();
  say("Saved.");
  return true;
}

async function exportJob() {
  if (isDirty() && !(await save())) return;
  try {
    job = await post(`/jobs/${jobId}/export`);
  } catch (e) {
    say(`Not exported: ${e.message}`, true);
    return;
  }
  say("Export queued…");
  showJob();
  poll();
}

async function rerun() {
  const titles = setlistTitles(plan);
  const edited = JSON.stringify(titles) !== loadedTitles;
  const ok = confirm(
    (edited
      ? `Analyze again for these ${titles.length} songs, with these album fields?`
      : "Analyze again with these album fields? The setlist is looked up again.") +
      " The new plan replaces this one, including any moved cuts.",
  );
  if (!ok) return;
  const body = Object.fromEntries(ALBUM_FIELDS.map((k) => [k, plan.priors[k] || null]));
  body.titles = edited ? titles : null;
  try {
    job = await post(`/jobs/${jobId}/rerun`, body);
  } catch (e) {
    say(`Not re-run: ${e.message}`, true);
    return;
  }
  say("Re-running the analysis…");
  showJob();
  poll();
}

$("save").addEventListener("click", save);
$("export").addEventListener("click", exportJob);
$("rerun").addEventListener("click", rerun);
setupFolder("output", "choose-output", "output-dir", say);
setupFormat(say);

window.addEventListener("beforeunload", (e) => {
  if (isDirty()) e.preventDefault();
});

// --- loading and polling ------------------------------------------------------------

async function refresh() {
  const before = job;
  job = await get(`/jobs/${jobId}`);
  const finished = before !== null && busy(before) && !busy(job);
  const reanalyzed = finished && job.status === "awaiting_review"; // a re-run's new plan
  if (job.plan && (plan === null || reanalyzed)) setPlan(job.plan);
  showJob();
  if (finished || before === null) {
    showFiles(jobId).catch((e) => say(`File details unavailable: ${e.message}`, true));
    if (job.status === "failed") say(`Failed: ${job.error}`, true);
    else if (job.status === "done" && job.album_dir) {
      say(`Exported ${job.tracks.length} tracks to ${job.album_dir}.`);
    } else if (reanalyzed) say("New plan ready.");
  }
  if (plan && !wave && !busy(job)) ensureWave();
  if (plan && (covers === null || finished) && !busy(job)) loadCovers();
}

async function poll() {
  if (polling) return;
  polling = true;
  try {
    while (busy(job)) {
      await new Promise((r) => setTimeout(r, POLL_MS));
      await refresh();
    }
  } catch (e) {
    say(e.message, true);
  } finally {
    polling = false;
  }
}

// In a job's row: the glass starts from the cover the list preloaded, before any fetch.
if (EMBED && ["thumbnail", "thumbnail_wide", "album", "file"].includes(START_COVER)) {
  tellBackdrop(`/jobs/${encodeURIComponent(jobId)}/cover/${START_COVER}.jpg?v=0`);
}

refresh()
  .then(() => {
    if (busy(job)) {
      if (!job.progress) say(`Waiting for the worker (${statusText(job)})…`);
      poll();
    } else if (!job.plan) say("No plan yet.");
  })
  .catch((e) => say(`Could not load the job: ${e.message}`, true))
  // drawn (pictures still on their way): the job list shows this page now, not at "load"
  .finally(() => {
    window.livesplitterTrace?.(`job drawn (${plan?.segments.length ?? 0} tracks)`);
    window.frameElement?.dispatchEvent(new CustomEvent("page-ready"));
  });
