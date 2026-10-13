// Review page: waveform with one region per segment, edits, save / export / re-run.

import WaveSurfer from "./vendor/wavesurfer-7.12.12/wavesurfer.esm.js";
import RegionsPlugin from "./vendor/wavesurfer-7.12.12/regions.esm.js";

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
const COLORS = {
  high: "rgba(46, 158, 91, 0.22)",
  mid: "rgba(217, 154, 30, 0.28)",
  low: "rgba(214, 69, 69, 0.28)",
};
const DELETED_COLOR = "rgba(128, 128, 128, 0.18)"; // a deleted track: not exported
const ALBUM_FIELDS = ["artist", "date", "venue_intro", "venue", "city"];
const FOLLOW_KEY = "review.follow"; // this browser's choice, kept across pages and reloads

const jobId = decodeURIComponent(location.pathname.split("/").filter(Boolean).pop());
const $ = (id) => document.getElementById(id);

let job = null; // the API's JobDetail
let plan = null; // the plan being edited
let savedJson = null; // the plan as last saved / loaded, to know if there are edits
let loadedTitles = null; // song titles as loaded: a re-run sends titles only if edited
let history = []; // undo stack of earlier plans
let dragBase = null; // the plan when the current drag started (one undo step per drag)
let ws = null;
let regions = null;
let duration = 0;
let polling = false;
let currentRow = -1; // the highlighted segment (timeupdate fires every frame)

// --- messages and state -------------------------------------------------------------

function say(text, error = false) {
  $("message").textContent = text;
  $("message").className = `message small${error ? " error" : ""}`;
}

const isDirty = () => plan !== null && JSON.stringify(plan) !== savedJson;
window.reviewIsDirty = isDirty; // the job list asks before closing this page's row

function updateDirty() {
  $("dirty").textContent = isDirty() ? "unsaved changes" : "";
  $("undo").disabled = history.length === 0;
}

function showJob() {
  const p = job.plan?.priors;
  const title = [p?.artist, p?.date].filter(Boolean).join(" – ") || "Review";
  $("heading").textContent = title;
  document.title = `${title} – Concert Splitter`;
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

const coverChoice = () => plan.cover ?? (covers?.thumbnail ? "thumbnail" : "none");

function coverNote(choice) {
  if (choice === "none") return "No cover art: the tracks get none.";
  if (choice === "thumbnail") return "The video's thumbnail, squared.";
  if (choice === "file") return "Your picture, squared.";
  const a = covers?.album;
  if (!a) return "";
  const year = a.date ? ` (${a.date.slice(0, 4)})` : "";
  const what = a.kind === "live" ? "Live release of this show" : "Studio album";
  const songs = a.kind === "studio" ? ` · ${a.songs} of ${a.of} songs are on it` : "";
  return `${what}: ${a.title}${year}${songs}. From the Cover Art Archive.`;
}

function showCover() {
  if (!plan) return;
  const choice = coverChoice();
  const thumb = $("cover").querySelector('option[value="thumbnail"]');
  thumb.disabled = covers !== null && !covers.thumbnail && choice !== "thumbnail";
  thumb.textContent = thumb.disabled ? "YouTube thumbnail (none for this source)" : "YouTube thumbnail";
  $("cover").value = choice;
  const img = $("cover-img");
  img.hidden = choice === "none";
  if (!img.hidden) img.src = `/jobs/${jobId}/cover/${choice}.jpg?v=${coverVersion}`;
  $("cover-note").textContent = coverNote(choice);
  tellBackdrop(img.hidden ? null : img.src);
}

// Inside a job's row on the job list: that row shows this cover, blurred, behind the page.
function tellBackdrop(src) {
  window.frameElement?.dispatchEvent(new CustomEvent("cover", { detail: src }));
}

async function loadCovers() {
  try {
    covers = await get(`/jobs/${jobId}/covers`);
  } catch {
    covers = null; // not analyzed yet
  }
  showCover();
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
  // the one found before, unless the artist has been edited since
  if (want === "album" && covers?.album?.artist !== plan.priors.artist) {
    $("cover-note").textContent = "Looking for the album on MusicBrainz…";
    try {
      covers = { ...covers, album: await post(`/jobs/${jobId}/cover/album`, plan.priors) };
      coverVersion += 1;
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
  $("cover-note").textContent = `Uploading ${file.name}…`;
  try {
    const res = await fetch(`/jobs/${jobId}/cover/file`, {
      method: "PUT", body: file, headers: { "Content-Type": "application/octet-stream" },
    }); // prettier-ignore
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    covers = await res.json();
    coverVersion += 1;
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

async function initWave() {
  if (ws) return;
  const res = await fetch(`/jobs/${jobId}/peaks`);
  if (!res.ok) throw new Error(`waveform: ${res.status}`);
  const data = await res.json();
  duration = job.duration_s || data.duration;
  const peaks = Float32Array.from(data.peaks, (v) => v / data.scale);
  const style = getComputedStyle(document.documentElement);
  regions = RegionsPlugin.create();
  ws = WaveSurfer.create({
    container: $("wave"),
    url: `/jobs/${jobId}/preview.mp3`,
    peaks: [peaks],
    duration,
    height: 110,
    waveColor: style.getPropertyValue("--wave").trim(),
    progressColor: style.getPropertyValue("--progress").trim(),
    cursorColor: style.getPropertyValue("--accent").trim(),
    cursorWidth: 2,
    barWidth: 2,
    barGap: 1,
    normalize: true,
    ...scrollOptions($("follow").checked),
    plugins: [regions],
  });
  await new Promise((resolve, reject) => {
    ws.once("ready", resolve);
    ws.once("error", (e) => reject(e instanceof Error ? e : new Error(String(e))));
  });
  regions.on("region-update", (r, side) => onDrag(r, side, false));
  regions.on("region-updated", (r, side) => onDrag(r, side, true));
  ws.on("timeupdate", onTime);
  ws.on("play", () => ($("play").textContent = "⏸ Pause"));
  ws.on("pause", () => ($("play").textContent = "▶ Play"));
  syncRegions();
  onTime(0);
}

function cutTooltip(i) {
  const b = plan.boundaries[i - 1];
  return `Cut at ${clock(b.time_s, 1)} · confidence ${b.confidence.toFixed(2)}\n${
    b.reasons.join("\n") || "no reasons recorded"}`;
}

const regionColor = (s) => (s.skip ? DELETED_COLOR : COLORS[confidenceLevel(s.confidence)]);

// Regions mirror the plan: rebuilt when the count changes, otherwise moved in place.
function syncRegions() {
  if (!regions || !plan) return;
  const segs = plan.segments;
  let all = regions.getRegions();
  if (all.length !== segs.length) {
    regions.clearRegions();
    segs.forEach((s, i) =>
      regions.addRegion({
        id: String(i),
        start: s.start_s,
        end: s.end_s,
        drag: false,
        resizeStart: i > 0,
        resizeEnd: i < segs.length - 1,
        minLength: MIN_SEGMENT_S,
        color: regionColor(s),
        content: String(i + 1),
      }),
    );
    all = regions.getRegions();
  }
  all.forEach((r, i) => {
    const s = segs[i];
    const color = regionColor(s);
    if (r.start !== s.start_s || r.end !== s.end_s || r.color !== color) {
      r.setOptions({ start: s.start_s, end: s.end_s, color });
    }
    const handle = r.element?.querySelector('[part~="region-handle-left"]');
    if (handle && i > 0) handle.title = cutTooltip(i); // hover a cut: why it is there
    // the recording's start and end can't move: no handle (and no resize cursor) there
    if (handle) handle.style.display = i === 0 ? "none" : "";
    const right = r.element?.querySelector('[part~="region-handle-right"]');
    if (right) right.style.display = i === segs.length - 1 ? "none" : "";
  });
}

// A dragged edge is a cut: move it in the plan (which moves the neighbour too).
// The recording's own start and end are no cuts. The plugin still reports a press on
// them that moved a pixel ("update-end" ignores resizeStart/resizeEnd); acting on that
// threw inside the plugin, which then reported it on every redraw and froze the page.
function onDrag(region, side, done) {
  const i = Number(region.id);
  const cut = side === "start" ? i : i + 1;
  const isCut = (side === "start" || side === "end") && cut >= 1 && cut < plan?.segments.length;
  if ($("editor").disabled || !plan || !isCut) {
    if (done) syncRegions();
    return;
  }
  if (dragBase === null) dragBase = plan;
  plan = moveCut(dragBase, cut, side === "start" ? region.start : region.end);
  syncRegions();
  if (done) {
    if (plan !== dragBase) history.push(dragBase);
    dragBase = null;
    renderList();
    updateDirty();
  }
}

function onTime(t) {
  $("time").textContent = `${clock(t, 1)} / ${clock(duration)}`;
  if (!plan) return;
  const i = segmentAt(plan, t);
  if (i === currentRow) return;
  document.querySelector(`.segment[data-i="${currentRow}"]`)?.classList.remove("current");
  document.querySelector(`.segment[data-i="${i}"]`)?.classList.add("current");
  currentRow = i;
}

// --- transport ----------------------------------------------------------------------

const now = () => (ws ? ws.getCurrentTime() : 0);

function jump(direction) {
  if (!ws) return;
  const t = now();
  const cuts = cutTimes(plan);
  const target =
    direction < 0 ? cuts.filter((c) => c < t - 0.25).pop() : cuts.find((c) => c > t + 0.01);
  if (target !== undefined) ws.setTime(target);
}

function checkCut(t) {
  if (!ws) return;
  const cuts = cutTimes(plan);
  if (t === undefined) {
    if (!cuts.length) return;
    const here = now();
    t = cuts.reduce((a, b) => (Math.abs(b - here) < Math.abs(a - here) ? b : a));
  }
  ws.play(Math.max(0, t - CHECK_S), Math.min(duration, t + CHECK_S));
}

function split() {
  if (!commit(splitAt(plan, now()))) {
    say(`Can't split within ${MIN_SEGMENT_S} s of a cut or the ends.`, true);
  }
}

$("play").addEventListener("click", () => ws?.playPause());

// −30 −5 −1 +1 +5 +30: move the playhead (playing or not), within the recording.
const SEEK_S = [1, 5, 30];

function seekBy(seconds) {
  if (!ws) return;
  ws.setTime(Math.min(Math.max(now() + seconds, 0), duration));
}

$("seek").replaceChildren(
  ...[...SEEK_S.map((s) => -s).reverse(), ...SEEK_S].map((d) =>
    el("button", { type: "button", title: `${d < 0 ? "Back" : "Forward"} ${Math.abs(d)} s`,
                   onclick: () => seekBy(d) },
       `${d < 0 ? "−" : "+"}${Math.abs(d)}`), // prettier-ignore
  ),
);
$("prev").addEventListener("click", () => jump(-1));
$("next").addEventListener("click", () => jump(1));
$("check").addEventListener("click", () => checkCut());
$("split").addEventListener("click", split);
$("undo").addEventListener("click", undo);
$("zoom").addEventListener("input", (e) => ws?.zoom(Number(e.target.value)));

// Follow: the view scrolls with the playhead, keeping it centred. Off: the view stays
// where it was put (the line may run off it), handy while dragging cuts.
const scrollOptions = (follow) => ({ autoScroll: follow, autoCenter: follow });

function setFollow(follow) {
  $("follow").checked = follow;
  ws?.setOptions(scrollOptions(follow));
  try {
    localStorage.setItem(FOLLOW_KEY, follow ? "1" : "0");
  } catch {
    /* storage blocked: the choice lasts for this page only */
  }
}

try {
  $("follow").checked = localStorage.getItem(FOLLOW_KEY) !== "0"; // on unless turned off
} catch {
  /* storage blocked: on */
}
$("follow").addEventListener("change", (e) => setFollow(e.target.checked));

document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, select, textarea") || $("editor").disabled) return;
  if ((e.ctrlKey || e.metaKey) && e.key === "z") {
    e.preventDefault();
    undo();
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const actions = {
    " ": () => ws?.playPause(),
    "[": () => jump(-1),
    "]": () => jump(1),
    c: () => checkCut(),
    s: split,
    f: () => setFollow(!$("follow").checked),
  };
  const action = actions[e.key];
  if (action) {
    e.preventDefault();
    action();
  }
});

// --- segment list -------------------------------------------------------------------

function cutRow(i) {
  const b = plan.boundaries[i - 1];
  const t = b.time_s;
  const nudge = (d) =>
    el("button", { type: "button", title: `move the cut ${d > 0 ? "+" : ""}${d} s`,
                   onclick: () => commit(moveCut(plan, i, t + d)) },
       `${d > 0 ? "+" : "−"}${Math.abs(d)}`); // prettier-ignore
  return el(
    "li",
    { class: "cut", "data-cut": i },
    el("span", { class: "when" }, `✂ ${clock(t, 1)}`),
    el("span", { class: `conf ${confidenceLevel(b.confidence)}` }, b.confidence.toFixed(2)),
    el("span", { class: "reasons" }, b.reasons.join(" · ")),
    nudge(-1), nudge(-0.1), nudge(0.1), nudge(1),
    el("button", { type: "button", title: "play 5 s either side", onclick: () => checkCut(t) },
       "◀▶ Check"), // prettier-ignore
  );
}

function segmentRow(s, i, n, number) {
  const level = confidenceLevel(s.confidence);
  const joined = inSong(plan, i); // talk exported inside a song's track
  const title = el("input", { value: s.title, "aria-label": `title of track ${i + 1}` });
  title.addEventListener("change", () => {
    if (commit(setTitle(plan, i, title.value), { list: false })) updateRow(i);
  });
  const kind = el(
    "select",
    { class: "kind", "aria-label": `kind of track ${i + 1}` },
    el("option", { value: "song", selected: s.kind === "song" }, "song"),
    el("option", { value: "banter", selected: s.kind === "banter" }, "banter"),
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
      el("button", { type: "button", title: "play from the start", onclick: () => ws?.play(s.start_s) }, "▶"),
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
  for (const [group, b] of Object.entries(BULK)) {
    const idx = groups[group];
    const restore = idx.length > 0 && idx.every((i) => plan.segments[i].skip);
    const button = $(b.id);
    button.textContent = `${restore ? "Restore" : "Delete"} ${b.name}`;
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

function renderList() {
  renderBulk();
  renderTalk();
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
  if (plan && !ws && !busy(job)) {
    initWave().catch((e) => say(`Waveform unavailable: ${e.message}`, true));
  }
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

refresh()
  .then(() => {
    if (busy(job)) {
      if (!job.progress) say(`Waiting for the worker (${statusText(job)})…`);
      poll();
    } else if (!job.plan) say("No plan yet.");
  })
  .catch((e) => say(`Could not load the job: ${e.message}`, true));
