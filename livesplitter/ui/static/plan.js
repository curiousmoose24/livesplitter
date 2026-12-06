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
    kind: mergedKind(a.kind, b.kind),
    skip: Boolean(a.skip && b.skip), // a kept half keeps the whole
  };
  out.segments.splice(i, 2, merged);
  return normalize(out);
}

// A merge with a song is that song; talk with applause is talk (the applause it earned).
function mergedKind(a, b) {
  if (a === "song" || b === "song") return "song";
  return a === "banter" || b === "banter" ? "banter" : "applause";
}

export function setTitle(plan, i, title) {
  const out = copy(plan);
  const seg = out.segments[i];
  seg.title = title;
  seg.reasons = (seg.reasons || []).filter((r) => r !== UNLABELED && r !== FROM_BANTER); // by hand now
  return normalize(out);
}

export const KINDS = ["song", "banter", "applause"]; // models.SegmentKind

export function setKind(plan, i, kind) {
  if (!KINDS.includes(kind)) throw new RangeError(`bad kind ${kind}`);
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

// Banter by where it is: before the first song (intro), after the last one (outro), or
// between songs. Indexes into plan.segments. Without songs, all of it is "banter".
export function banterGroups(plan) {
  const segs = plan.segments;
  const songs = segs.flatMap((s, i) => (s.kind === "song" ? [i] : []));
  const groups = { intro: [], outro: [], banter: [] };
  segs.forEach((s, i) => {
    if (s.kind !== "banter") return;
    if (songs.length && i < songs[0]) groups.intro.push(i);
    else if (songs.length && i > songs[songs.length - 1]) groups.outro.push(i);
    else groups.banter.push(i);
  });
  return groups;
}

// Delete (or restore) several tracks at once: one edit, one undo step.
export function setDeletedMany(plan, indexes, deleted) {
  const out = copy(plan);
  for (const i of indexes) out.segments[i].skip = Boolean(deleted);
  return out;
}

// How talk is exported: "separate" (tracks of its own) or "in_songs" (part of the song
// before it; an intro, of the song after it). The segments stay; only export groups them.
export function setTalk(plan, talk) {
  if (talk !== "separate" && talk !== "in_songs") throw new RangeError(`bad talk mode ${talk}`);
  if ((plan.talk ?? "separate") === talk) return plan;
  const out = copy(plan);
  out.talk = talk;
  return out;
}

// How applause is exported: "in_songs" (part of the song it follows; before the first
// song, of that song) or "separate" (tracks of its own). As talk: only export groups it.
export function setApplause(plan, applause) {
  if (applause !== "separate" && applause !== "in_songs") throw new RangeError(`bad applause mode ${applause}`);
  if ((plan.applause ?? "in_songs") === applause) return plan;
  const out = copy(plan);
  out.applause = applause;
  return out;
}

// Whether a segment of ``kind`` goes into a song's track (export/layout.py joins_song).
export function joinsSong(plan, kind) {
  return (kind === "banter" && plan.talk === "in_songs") ||
    (kind === "applause" && (plan.applause ?? "in_songs") === "in_songs"); // prettier-ignore
}

// The segment indexes each exported track is made of, in order (deleted: in none). As
// export/layout.py track_groups: talk and applause set "in_songs" go into a song's
// track (each song takes those after it, its run's first song those before it too, in
// a run of kept segments that follow one another); talk or applause as tracks of their
// own, and a run without a song, are tracks by themselves.
export function trackGroups(plan) {
  const segs = plan.segments;
  const runs = [];
  let current = null; // the run being built: consecutive, kept, joinable
  segs.forEach((s, i) => {
    if (s.skip) {
      current = null;
    } else if (s.kind !== "song" && !joinsSong(plan, s.kind)) {
      runs.push([i]); // a track of its own: nothing joins across it
      current = null;
    } else if (current && current[current.length - 1] === i - 1) {
      current.push(i);
    } else {
      current = [i];
      runs.push(current);
    }
  });
  const groups = [];
  for (const run of runs) {
    const songs = run.filter((i) => segs[i].kind === "song");
    if (!songs.length) {
      for (const i of run) groups.push([i]);
      continue;
    }
    const starts = [run[0], ...songs.slice(1)];
    starts.forEach((a, k) => {
      const b = k + 1 < starts.length ? starts[k + 1] : run[run.length - 1] + 1;
      groups.push(Array.from({ length: b - a }, (_, j) => a + j));
    });
  }
  return groups;
}

// The track number export gives each segment (deleted: null). Talk in a song shares the
// song's number.
export function trackNumbers(plan) {
  const out = plan.segments.map(() => null);
  trackGroups(plan).forEach((group, k) => group.forEach((i) => (out[i] = k + 1)));
  return out;
}

// Whether segment ``i`` is talk or applause that export puts inside a song's track.
export function inSong(plan, i) {
  const s = plan.segments[i];
  return s.kind !== "song" && joinsSong(plan, s.kind) && !s.skip &&
    trackGroups(plan).some((g) => g.length > 1 && g.includes(i)); // prettier-ignore
}

// The cover art: "thumbnail", "thumbnail_wide", "album", "file" or "none" (models.CoverChoice).
export function setCover(plan, cover) {
  if (!["thumbnail", "thumbnail_wide", "album", "file", "none"].includes(cover)) throw new RangeError(`bad cover ${cover}`);
  if (plan.cover === cover) return plan; // nothing to undo
  const out = copy(plan);
  out.cover = cover;
  return out;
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
