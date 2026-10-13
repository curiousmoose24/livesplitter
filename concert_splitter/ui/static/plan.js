// Plan editing as pure functions: every edit returns a new plan, never mutates.
//
// A plan is the API's SplitPlan: contiguous segments from 0 to the end, and one
// boundary per cut (segment i > 0 starts at boundary i - 1). Edits keep that true by
// construction: a cut is one shared time, so moving it moves both neighbours.
// `validate` mirrors the server's check (export.check_plan), which rejects anything
// else with a 422.

export const MIN_SEGMENT_S = 1.0; // a cut can't be dragged closer than this to another
export const UNLABELED = "unlabeled";
export const FROM_BANTER = "title from banter"; // the band announced it (task 13)
export const BY_HAND = "set by hand";
// As decide/segments.py: "Track NN" songs count half, titles heard in banter 0.75.
const UNLABELED_FACTOR = 0.5;
const BANTER_TITLE_FACTOR = 0.75;

const AUTO_TITLE = /^Track \d+$/; // the "Track NN" names unlabeled songs get
const round = (t) => Math.round(t * 1000) / 1000; // ms: plenty, and exact ties
const copy = (plan) => structuredClone(plan);

export function isUnlabeled(segment) {
  return segment.kind === "song" && (segment.reasons || []).includes(UNLABELED);
}

export function isFromBanter(segment) {
  return segment.kind === "song" && (segment.reasons || []).includes(FROM_BANTER);
}

function titleFactor(segment) {
  if (isUnlabeled(segment)) return UNLABELED_FACTOR;
  return isFromBanter(segment) ? BANTER_TITLE_FACTOR : 1;
}

export function cutTimes(plan) {
  return plan.segments.slice(1).map((s) => s.start_s);
}

// Boundaries, indexes and confidences from the segments (after any structural edit).
// Cuts that did not move keep their boundary; new or moved ones are certain. Unlabeled
// songs are renumbered "Track NN" by song order, as decide/segments.py names them.
function normalize(plan) {
  const old = new Map(plan.boundaries.map((b) => [round(b.time_s), b]));
  plan.boundaries = cutTimes(plan).map(
    (t) => old.get(round(t)) || { time_s: t, confidence: 1, reasons: [BY_HAND] },
  );
  const conf = [1, ...plan.boundaries.map((b) => b.confidence), 1];
  let song = 0;
  plan.segments.forEach((s, i) => {
    s.index = i;
    if (s.kind === "song") song += 1;
    if (isUnlabeled(s) && AUTO_TITLE.test(s.title)) s.title = `Track ${String(song).padStart(2, "0")}`;
    s.confidence = Math.min(conf[i], conf[i + 1]) * titleFactor(s);
  });
  return plan;
}

// The range cut `i` (1..n-1, the start of segment i) may move in.
export function cutRange(plan, i) {
  const segs = plan.segments;
  return [segs[i - 1].start_s + MIN_SEGMENT_S, segs[i].end_s - MIN_SEGMENT_S];
}

// Move cut `i` to `t` (clamped between its neighbours).
export function moveCut(plan, i, t) {
  if (i < 1 || i >= plan.segments.length) throw new RangeError(`no cut ${i}`);
  const [lo, hi] = cutRange(plan, i);
  if (lo > hi) return plan; // both neighbours already at their minimum
  t = round(Math.min(Math.max(t, lo), hi));
  if (t === plan.segments[i].start_s) return plan;
  const out = copy(plan);
  out.segments[i - 1].end_s = t;
  out.segments[i].start_s = t; // a new time: normalize() makes it a hand-set cut
  return normalize(out);
}

// The segment index containing `t` (cuts belong to the segment they start).
export function segmentAt(plan, t) {
  const segs = plan.segments;
  for (let i = segs.length - 1; i > 0; i--) if (t >= segs[i].start_s) return i;
  return 0;
}

// Split the segment under `t` there. Returns null if too close to an edge.
export function splitAt(plan, t) {
  t = round(t);
  const i = segmentAt(plan, t);
  const seg = plan.segments[i];
  if (t - seg.start_s < MIN_SEGMENT_S || seg.end_s - t < MIN_SEGMENT_S) return null;
  const out = copy(plan);
  const first = { ...out.segments[i], end_s: t };
  const second = { ...out.segments[i], start_s: t }; // banter stays banter
  if (seg.kind === "song") Object.assign(second, { title: "Track 0", reasons: [UNLABELED] });
  out.segments.splice(i, 1, first, second);
  return normalize(out);
}

// Merge segment `i` with the next one: the cut between them goes away.
export function mergeWithNext(plan, i) {
  if (i < 0 || i >= plan.segments.length - 1) return null;
  const out = copy(plan);
  const [a, b] = out.segments.slice(i, i + 2);
  // keep a real title, and a song's over a banter's ("Intro" + a song is that song)
  let keep = isUnlabeled(a) && !isUnlabeled(b) ? b : a;
  if (a.kind !== b.kind) keep = a.kind === "song" ? a : b;
  const merged = {
    ...keep,
    start_s: a.start_s,
    end_s: b.end_s,
    kind: a.kind === "song" || b.kind === "song" ? "song" : "banter",
    skip: Boolean(a.skip && b.skip), // a kept half keeps the whole
  };
  out.segments.splice(i, 2, merged);
  return normalize(out);
}

export function setTitle(plan, i, title) {
  const out = copy(plan);
  const seg = out.segments[i];
  seg.title = title;
  seg.reasons = (seg.reasons || []).filter((r) => r !== UNLABELED && r !== FROM_BANTER); // by hand now
  return normalize(out);
}

export function setKind(plan, i, kind) {
  if (kind !== "song" && kind !== "banter") throw new RangeError(`bad kind ${kind}`);
  const out = copy(plan);
  out.segments[i].kind = kind;
  return normalize(out);
}

// Delete (or restore) a track: it stays in the plan, so the cuts around it stay, and
// export leaves it out. The tracks after it are numbered without it.
export function setDeleted(plan, i, deleted) {
  const out = copy(plan);
  out.segments[i].skip = Boolean(deleted);
  return out;
}

// The track numbers export gives: deleted tracks have none (null).
export function trackNumbers(plan) {
  let n = 0;
  return plan.segments.map((s) => (s.skip ? null : ++n));
}

export function setAlbum(plan, fields) {
  const out = copy(plan);
  for (const k of ["artist", "date", "venue_intro", "venue", "city"]) {
    if (k in fields) out.priors[k] = fields[k] ? String(fields[k]).trim() || null : null;
  }
  return out;
}

// Problems that would make the server reject the plan (empty list: fine).
export function validate(plan, duration) {
  const segs = plan.segments;
  const problems = [];
  if (!segs.length) return ["the plan has no segments"];
  if (segs.every((s) => s.skip)) problems.push("every track is deleted");
  if (segs[0].start_s !== 0) problems.push("the first segment doesn't start at 0");
  segs.forEach((s, i) => {
    if (s.index !== i) problems.push(`segment ${i} has index ${s.index}`);
    if (!(s.end_s > s.start_s)) problems.push(`segment ${i + 1} is empty`);
    if (!String(s.title || "").trim()) problems.push(`segment ${i + 1} has no title`);
    if (i > 0 && Math.abs(segs[i - 1].end_s - s.start_s) > 1e-6) {
      problems.push(`segments ${i} and ${i + 1} are not contiguous`);
    }
  });
  if (duration !== undefined && Math.abs(segs[segs.length - 1].end_s - duration) > 1) {
    problems.push("the last segment doesn't end with the audio");
  }
  const cuts = cutTimes(plan).map(round);
  const bounds = plan.boundaries.map((b) => round(b.time_s));
  if (cuts.length !== bounds.length || cuts.some((t, k) => t !== bounds[k])) {
    problems.push("boundaries don't match the cuts");
  }
  return problems;
}

// Every song's title in order, as the setlist for "re-run with these priors". Unlabeled
// "Track NN" songs count too: how many songs there are matters more than their names.
export function setlistTitles(plan) {
  return plan.segments.filter((s) => s.kind === "song").map((s) => s.title);
}

// Color for a confidence: green >= 0.8, amber 0.5-0.8, red < 0.5.
export function confidenceLevel(c) {
  return c >= 0.8 ? "high" : c >= 0.5 ? "mid" : "low";
}

export function clock(seconds, decimals = 0) {
  const neg = seconds < 0;
  const f = 10 ** decimals;
  let t = Math.round(Math.abs(seconds) * f) / f;
  const h = Math.floor(t / 3600);
  t -= h * 3600;
  const m = Math.floor(t / 60);
  const s = (t - m * 60).toFixed(decimals).padStart(decimals ? 3 + decimals : 2, "0");
  return `${neg ? "-" : ""}${h ? `${h}:${String(m).padStart(2, "0")}` : m}:${s}`;
}
