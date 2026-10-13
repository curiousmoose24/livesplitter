# Task 08 — Cut snapping, gap policy, segment assembly

## Goal
Turn the boundaries from task 07 into a final, contiguous list of `Segment`s with clean cut points and titles. Then wrap it in a `SplitPlan`.

## Scope
Put this in `concert_splitter/decide/segments.py`, with one entry point:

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
- No segment is shorter than `min_song_s`, unless it is banter or the true intro or outro.

## Implementation notes
- `Segment` gained `reasons: list[str]`, which defaults to empty and holds e.g. `"unlabeled"` (task 01 updated). `SplitPlan.boundaries` holds the final cuts, one per internal segment edge, with the alignment's reasons plus how the cut was placed (`"gap 12 s: cut at its end"`, `"moved +1.6 s"`).
- Gap regions bridge `gap_score` dips shorter than 1 s. A boundary up to `snap_window_s` outside a gap (e.g. on the novelty edge) uses that gap.
- Snapping picks the lowest-`rms_db` frame center within the policy's window: `[end − w, end]`, `[start, start + w]`, or `±w` without a gap. It never leaves the gap, and on ties it picks the frame nearest the anchor.
- "No music" uses task 05's `music` (smoothed over 3 s, > 0.5), or else the frames outside both gaps and `silence`. Music starts where 80% of the next 10 s is music. An intro or outro without music becomes banter if longer than 60 s; a shorter one stays with its song, and a cut inside it is dropped.
- Song segments shorter than `min_song_s` merge across their lower-confidence boundary, preferring a song neighbor.
- `Track NN` counts songs only (banter isn't numbered). Unlabeled songs have their confidence halved.
