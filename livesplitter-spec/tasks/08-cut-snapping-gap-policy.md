# Task 08 — Cut snapping, gap policy, segment assembly

## Goal
Turn the boundaries from task 07 into a final, contiguous list of `Segment`s with clean cut points and titles. Then wrap it in a `SplitPlan`.

## Scope
Put this in `livesplitter/decide/segments.py`, with one entry point:

```
build_plan(job, priors, signals, boundaries, duration_s, settings, hints=()) -> SplitPlan
```

`hints` are task 13's title hints (`signals.banter.TitleHint`); without them, nothing changes.

1. **Gap regions.** Around each boundary, mark the contiguous region where `gap_score > 0.5` as that boundary's gap: applause, banter, or both.
2. **Gap policy** (`settings.gap_policy`):
   - `to_previous` (the default): place the cut at the end of the gap. The applause stays with the song that earned it.
   - `to_next`: place the cut at the start of the gap.
   - `separate_if_long`: if the gap is at least `banter_separate_min_s` long, emit it as its own `Segment(kind="banter")` titled `"Banter"`. Otherwise fall back to `to_previous`.
3. **Snapping.** Move each cut to the lowest `rms_db` point within `±snap_window_s`. Never move a cut out of its gap region. If there's no gap, snap to the nearest energy minimum.
4. **Contiguity.**
   - Each segment's `end_s` equals the next segment's `start_s`.
   - The first segment starts at 0 and the last ends at `duration_s`. Nothing is dropped and nothing overlaps.
   - A pre-show intro or a post-show tail longer than 60 s with no music becomes its own banter segment. A shorter one merges into the neighboring song.
5. **Titles.**
   - Assign titles from the priors' entries in order.
   - If the song count differs from the entries (Mode B, or a setlist mismatch), give the extras the title `Track NN`. Lower their confidence and add the reason `"unlabeled"`.
6. **Confidence.** Each segment's confidence is the minimum of its two boundary confidences.

- `separate_if_long` also separates a shorter gap with at least `banter_separate_talk_s` (5 s) of transcribed talk in it (task 13 addendum).

## Acceptance criteria
- A property test checks contiguity and coverage for random boundary sets.
- Each gap policy produces the expected cut positions on a fixture.
- No segment is shorter than `min_song_s`, unless it is banter, applause, or the true intro or outro.
- **Talk is gap:** the transcript's talk (task 13's `banter`, pauses under 2 s bridged) counts as gap even where the tagger hears music under it (tuning, a strum between words), so talk near a cut can become its own banter. In a stretch without music (`music_mask`) holding at least `banter_separate_talk_s` of talk, everything from its first word to its last is one gap, however long the pauses between (a band introduced one by one, a cheer and a drum hit after each name): `spoken_stretches`.
- **Banter ends where the music keeps going:** the music "comes back" at the first music frame of a stretch that stays music (65 % of the next 10 s, its first 3 s unbroken: a song that starts, stops and starts again is 70–85 %, a strum or tuning between words 20–40 % and about 1 s long), not at a strum or a bit of tuning; the cut is the quietest point from the last word to there.
- **Applause** (`split_applause`, after the cuts are placed): where task 05's `applause` (smoothed over 1 s; reaching 0.5, and from there held down to 0.35, as applause fades unevenly; dips under 1 s bridged) runs for at least 3 s at a song's end (ending within 4 s of the song's cut, which lands in the quiet after it, or up to 15 s before it when what follows is at least 10 dB quieter than the song's median level: tuning, a few words; louder, it was cheering during the song), walking back from its end through dips and the cheers before the clapping takes off (up to 4 s each) as long as there is no music, the song is cut where the applause has taken over from the music (`music` < 0.5) — or, when that cut is already as loud as the applause (its median level) and up to 1.5 s before it there is a moment at least 10 dB quieter (the last note died away, then the room erupted: the tagger heard the first claps as music), at that moment's quietest frame (`rms_db`) — and the rest is an `"applause"` segment titled "Applause"; the same for applause at the recording's start, before the first song's music. A song left shorter than `min_song_s` keeps its applause. The new cut's reasons say how sure and how long ("applause 0.89 for 8 s"). Without the tagger's `applause` (older analyses) nothing is split.

## Implementation notes
- `Segment` gained `reasons: list[str]`, which defaults to empty and holds e.g. `"unlabeled"` (task 01 updated). `SplitPlan.boundaries` holds the final cuts, one per internal segment edge, with the alignment's reasons plus how the cut was placed (`"gap 12 s: cut at its end"`, `"moved +1.6 s"`).
- Gap regions bridge `gap_score` dips shorter than 1 s. A boundary up to `snap_window_s` outside a gap (e.g. on the novelty edge) uses that gap.
- Snapping picks the lowest-`rms_db` frame center within the policy's window: `[end − w, end]`, `[start, start + w]`, or `±w` without a gap. It never leaves the gap, and on ties it picks the frame nearest the anchor.
- "No music" uses task 05's `music` (smoothed over 3 s, > 0.5), or else the frames outside both gaps and `silence`. Music starts where 80% of the next 10 s is music. An intro or outro without music becomes banter if longer than 60 s; a shorter one stays with its song, and a cut inside it is dropped.
- Song segments shorter than `min_song_s` merge across their lower-confidence boundary, preferring a song neighbor.
- `Track NN` counts songs only (banter isn't numbered). Unlabeled songs have their confidence halved.
