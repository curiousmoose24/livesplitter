// Task 11: plan edits in the review page (run by tests/ui/test_ui.py, or `node --test`).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  inSong,
  setTalk,
  setApplause,
  trackGroups,
  setCover,
  banterGroups,
  setDeletedMany,
  setDeleted,
  trackNumbers,
  BY_HAND,
  FROM_BANTER,
  MIN_SEGMENT_S,
  clock,
  confidenceLevel,
  cutTimes,
  mergeWithNext,
  moveCut,
  segmentAt,
  setAlbum,
  setKind,
  setTitle,
  setlistTitles,
  splitAt,
  validate,
} from "../../livesplitter/ui/static/plan.js";

const DURATION = 600;

function plan() {
  const cuts = [0, 180, 200, 420, DURATION];
  const conf = [0.9, 0.6, 0.3];
  return {
    job_id: "j",
    priors: { artist: "The Band", date: null, venue: null, city: null, entries: [] },
    boundaries: conf.map((c, k) => ({ time_s: cuts[k + 1], confidence: c, reasons: [`r${k}`] })),
    segments: [
      ["Opener", "song", []],
      ["Banter", "banter", []],
      ["Middle", "song", []],
      ["Track 03", "song", ["unlabeled"]],
    ].map(([title, kind, reasons], i) => ({
      index: i,
      start_s: cuts[i],
      end_s: cuts[i + 1],
      kind,
      title,
      reasons,
      confidence: 0,
    })),
  };
}

test("the fixture is a valid plan", () => {
  assert.deepEqual(validate(plan(), DURATION), []);
});

test("moving a cut moves both neighbours and marks it as set by hand", () => {
  const p = moveCut(plan(), 2, 210.4);
  assert.equal(p.segments[1].end_s, 210.4);
  assert.equal(p.segments[2].start_s, 210.4);
  assert.deepEqual(p.boundaries[1], { time_s: 210.4, confidence: 1, reasons: [BY_HAND] });
  assert.equal(p.boundaries[0].confidence, 0.9); // the others keep their evidence
  assert.deepEqual(validate(p, DURATION), []);
});

test("a cut can't pass its neighbours", () => {
  const p = moveCut(plan(), 2, 10);
  assert.equal(p.segments[2].start_s, 180 + MIN_SEGMENT_S);
  const q = moveCut(plan(), 3, 9999);
  assert.equal(q.segments[3].start_s, DURATION - MIN_SEGMENT_S);
  assert.throws(() => moveCut(plan(), 0, 5));
});

test("editing never mutates the original", () => {
  const p = plan();
  const before = JSON.stringify(p);
  moveCut(p, 1, 100);
  splitAt(p, 300);
  mergeWithNext(p, 0);
  setTitle(p, 0, "x");
  setAlbum(p, { artist: "y" });
  assert.equal(JSON.stringify(p), before);
});

test("segment confidence follows its two cuts; unlabeled songs count half", () => {
  const p = moveCut(plan(), 1, 170);
  assert.deepEqual(
    p.segments.map((s) => s.confidence),
    [1, 0.6, 0.3, 0.15],
  );
});

test("split at the playhead adds an unlabeled song after it", () => {
  const p = splitAt(plan(), 300);
  assert.equal(p.segments.length, 5);
  assert.equal(p.segments[2].end_s, 300);
  assert.deepEqual([p.segments[3].title, p.segments[3].reasons], ["Track 03", ["unlabeled"]]);
  assert.equal(p.segments[4].title, "Track 04"); // renumbered by song order
  assert.deepEqual(cutTimes(p), [180, 200, 300, 420]);
  assert.deepEqual(validate(p, DURATION), []);
  assert.equal(splitAt(plan(), 180.5), null); // too close to a cut
  const b = splitAt(plan(), 190); // banter splits into two banters, nothing unlabeled
  assert.deepEqual([b.segments[2].title, b.segments[2].kind, b.segments[2].reasons],
                   ["Banter", "banter", []]); // prettier-ignore
  assert.equal(b.segments[4].title, "Track 03");
});

test("merge removes the cut and keeps a real title", () => {
  const p = mergeWithNext(plan(), 0);
  assert.deepEqual(p.segments.map((s) => s.title), ["Opener", "Middle", "Track 03"]);
  assert.equal(p.segments[0].end_s, 200);
  const q = mergeWithNext(setTitle(plan(), 2, "Track 99"), 2); // labeled now, then merged
  assert.equal(q.segments[2].title, "Track 99");
  const r = mergeWithNext(splitAt(plan(), 300), 2);
  assert.equal(r.segments[2].title, "Middle");
  assert.equal(mergeWithNext(plan(), 3), null); // nothing after the last one
  assert.deepEqual(validate(p, DURATION), []);
});

test("merging banter into a song keeps the song's title", () => {
  const intro = setKind(setTitle(plan(), 0, "Intro"), 0, "banter"); // Intro, Banter, Middle, ...
  const p = mergeWithNext(setTitle(setKind(intro, 1, "song"), 1, "First Song"), 0); // Intro + a song
  assert.deepEqual([p.segments[0].title, p.segments[0].kind], ["First Song", "song"]);
  const q = mergeWithNext(plan(), 1); // Banter + "Middle"
  assert.deepEqual([q.segments[1].title, q.segments[1].kind], ["Middle", "song"]);
  const r = mergeWithNext(setKind(plan(), 2, "banter"), 1); // two banters: the first's
  assert.deepEqual([r.segments[1].title, r.segments[1].kind], ["Banter", "banter"]);
});

test("unlabeled songs keep song-order numbers; names typed by hand are kept", () => {
  const p = setKind(plan(), 2, "banter"); // Middle isn't a song: Track 03 is song 2 now
  assert.equal(p.segments[3].title, "Track 02");
  const q = setKind(plan(), 1, "song"); // one more song before it
  assert.equal(q.segments[3].title, "Track 04");
  const r = setKind(setTitle(plan(), 3, "Track 7"), 1, "song"); // typed: no chip, no renumber
  assert.equal(r.segments[3].title, "Track 7");
});

test("the setlist for a re-run is every song, unlabeled ones too", () => {
  assert.deepEqual(setlistTitles(plan()), ["Opener", "Middle", "Track 03"]);
});

test("naming an unlabeled song drops the chip; kind and album fields", () => {
  let p = setTitle(plan(), 3, "Closer");
  assert.deepEqual(p.segments[3].reasons, []);
  assert.equal(p.segments[3].confidence, 0.3);
  p = setKind(p, 1, "song");
  assert.equal(p.segments[1].kind, "song");
  assert.throws(() => setKind(p, 1, "noise"));
  p = setAlbum(p, { artist: "  ", venue: "The Fillmore", date: "2024-05-17" });
  assert.deepEqual([p.priors.artist, p.priors.venue, p.priors.date], [null, "The Fillmore", "2024-05-17"]);
  p = setAlbum(p, { venue_intro: "Live at" });
  assert.equal(p.priors.venue_intro, "Live at");
  assert.equal(setAlbum(p, { venue_intro: "" }).priors.venue_intro, null);
  assert.equal(setAlbum(p, { venue_intro: "Recorded at" }).priors.venue_intro, "Recorded at"); // typed
  assert.deepEqual(setlistTitles(p), ["Opener", "Banter", "Middle", "Closer"]);
});

test("a title heard in banter keeps counting 0.75 through edits, until renamed", () => {
  const p0 = plan();
  p0.segments[2].reasons = [FROM_BANTER];
  let p = moveCut(p0, 1, 170); // any edit renormalizes every segment
  assert.equal(p.segments[2].confidence, 0.3 * 0.75); // min(0.6, 0.3) x 0.75
  p = setTitle(p, 2, "Typed By Hand");
  assert.deepEqual([p.segments[2].reasons, p.segments[2].confidence], [[], 0.3]);
});

test("validate catches broken plans", () => {
  const p = plan();
  p.segments[2].start_s = 201;
  assert.match(validate(p, DURATION).join(), /not contiguous/);
  const q = plan();
  q.segments[0].title = " ";
  assert.match(validate(q, DURATION).join(), /no title/);
  assert.match(validate(plan(), 700).join(), /end with the audio/);
});

// Deterministic PRNG, so a failure is reproducible.
function rng(seed) {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 2 ** 32;
    return seed / 2 ** 32;
  };
}

test("any sequence of drags, splits and merges stays contiguous", () => {
  for (let seed = 1; seed <= 200; seed++) {
    const r = rng(seed);
    let p = plan();
    for (let step = 0; step < 60; step++) {
      const n = p.segments.length;
      const op = r();
      if (op < 0.5 && n > 1) {
        p = moveCut(p, 1 + Math.floor(r() * (n - 1)), (r() * 1.2 - 0.1) * DURATION);
      } else if (op < 0.8) {
        p = splitAt(p, r() * DURATION) || p;
      } else {
        p = mergeWithNext(p, Math.floor(r() * n)) || p;
      }
      assert.deepEqual(validate(p, DURATION), [], `seed ${seed} step ${step}`);
      p.segments.forEach((s) => assert.ok(s.end_s - s.start_s >= MIN_SEGMENT_S - 1e-9));
    }
  }
});

test("segmentAt, confidence levels and clock", () => {
  assert.deepEqual([0, 179.9, 180, 599].map((t) => segmentAt(plan(), t)), [0, 0, 1, 3]);
  assert.deepEqual([0.8, 0.79, 0.5, 0.49].map(confidenceLevel), ["high", "mid", "mid", "low"]);
  assert.equal(clock(65), "1:05");
  assert.equal(clock(3725.25, 1), "1:02:05.3");
  assert.equal(clock(5.04, 1), "0:05.0");
});

test("a deleted track keeps its cuts and loses its number", () => {
  const p = setDeleted(plan(), 1, true);
  assert.deepEqual(cutTimes(p), cutTimes(plan())); // the plan still tiles
  assert.deepEqual(trackNumbers(p), [1, null, 2, 3]);
  assert.deepEqual(validate(p, DURATION), []);
  assert.equal(plan().segments[1].skip, undefined); // a new plan, not an edit in place
  assert.deepEqual(trackNumbers(setDeleted(p, 1, false)), [1, 2, 3, 4]);
  let all = plan();
  for (let i = 0; i < all.segments.length; i++) all = setDeleted(all, i, true);
  assert.deepEqual(validate(all, DURATION), ["every track is deleted"]);
  // merging with a kept neighbour keeps the whole
  assert.equal(mergeWithNext(p, 0).segments[0].skip, false);
  assert.equal(mergeWithNext(setDeleted(p, 2, true), 1).segments[1].skip, true);
});

test("banter groups: intro, between the songs, outro", () => {
  // Intro, Opener, Banter, Middle, Track 03, Outro
  const p = setKind(setKind(splitAt(splitAt(plan(), 10), 590), 0, "banter"), 5, "banter");
  assert.deepEqual(banterGroups(p), { intro: [0], banter: [2], outro: [5] });
  assert.deepEqual(banterGroups(plan()), { intro: [], banter: [1], outro: [] });
  const talk = setKind(setKind(setKind(plan(), 0, "banter"), 2, "banter"), 3, "banter");
  assert.deepEqual(banterGroups(talk), { intro: [], banter: [0, 1, 2, 3], outro: [] }); // no songs
});

test("deleting a group is one edit that keeps the cuts", () => {
  const p = setKind(splitAt(plan(), 590), 4, "banter"); // ..., Track 03, Outro
  const { banter, outro } = banterGroups(p);
  const q = setDeletedMany(p, [...banter, ...outro], true);
  assert.deepEqual(q.segments.map((s) => Boolean(s.skip)), [false, true, false, false, true]);
  assert.deepEqual(trackNumbers(q), [1, null, 2, 3, null]);
  assert.deepEqual(cutTimes(q), cutTimes(p));
  assert.deepEqual(validate(q, DURATION), []);
  assert.equal(p.segments[1].skip, undefined); // the original is untouched
  const back = setDeletedMany(q, outro, false);
  assert.deepEqual(back.segments.map((s) => Boolean(s.skip)), [false, true, false, false, false]);
});

test("the cover choice is an edit of its own", () => {
  const p = plan();
  const q = setCover(p, "album");
  assert.equal(q.cover, "album");
  assert.equal(p.cover, undefined); // not mutated
  assert.equal(setCover(q, "album"), q); // the same choice: no new plan, no undo step
  assert.equal(setCover(p, "thumbnail_wide").cover, "thumbnail_wide");
  assert.throws(() => setCover(p, "poster"), RangeError);
  assert.deepEqual(validate(q, DURATION), []);
});

// The same cases as export/layout.py's track_groups (tests/export/test_export.py).
const TALK_CASES = JSON.parse(readFileSync(new URL("../talk_cases.json", import.meta.url)));

const KIND_CODES = { s: "song", b: "banter", a: "applause" };

function talkPlan(codes, talk, applause = "in_songs") {
  return {
    job_id: "j", talk, applause, boundaries: [], priors: {},
    segments: codes.map((c, i) => ({
      index: i, start_s: 10 * i, end_s: 10 * (i + 1), title: `T${i}`, confidence: 1, reasons: [],
      kind: KIND_CODES[c[0]], skip: c.endsWith("-"),
    })),
  }; // prettier-ignore
}

for (const c of TALK_CASES) {
  test(`track groups: ${c.name}`, () => {
    if (c.groups) assert.deepEqual(trackGroups(talkPlan(c.segs, c.talk, c.applause)), c.groups);
    else assert.deepEqual(trackGroups(talkPlan(c.segs, "in_songs")), c.in_songs);
    const separate = c.segs.flatMap((code, i) => (code.endsWith("-") ? [] : [[i]]));
    assert.deepEqual(trackGroups(talkPlan(c.segs, "separate", "separate")), separate);
  });
}

test("talk in songs: shared numbers, and the switch is an edit of its own", () => {
  const p = talkPlan(["b", "s", "b", "s", "b"], "separate");
  assert.deepEqual(trackNumbers(p), [1, 2, 3, 4, 5]);
  const q = setTalk(p, "in_songs");
  assert.deepEqual(trackNumbers(q), [1, 1, 1, 2, 2]);
  assert.deepEqual([0, 1, 2, 3, 4].map((i) => inSong(q, i)), [true, false, true, false, true]);
  assert.equal(setTalk(q, "in_songs"), q); // no change, no undo step
  assert.equal(p.talk, "separate"); // not mutated
  assert.deepEqual(trackNumbers(setDeleted(q, 2, true)), [1, 1, null, 2, 2]);
  assert.throws(() => setTalk(p, "sometimes"), RangeError);
});

test("applause: its own kind, merged as talk is, in songs unless set apart", () => {
  const p = talkPlan(["s", "a", "b", "s"], "separate");
  assert.equal(setApplause(p, "in_songs"), p); // the default already: no edit
  const q = setApplause(p, "separate");
  assert.equal(q.applause, "separate");
  assert.deepEqual(trackNumbers(p), [1, 1, 2, 3]); // in its song
  assert.deepEqual(trackNumbers(q), [1, 2, 3, 4]);
  assert.ok(inSong(p, 1) && !inSong(q, 1));
  assert.throws(() => setApplause(p, "loud"), RangeError);
  assert.equal(setKind(p, 3, "applause").segments[3].kind, "applause");
  // a merge with a song is that song; applause with talk is talk
  assert.equal(mergeWithNext(p, 0).segments[0].kind, "song");
  assert.equal(mergeWithNext(p, 1).segments[1].kind, "banter");
});
