# Task 08 — Cut snapping, gap policy, segment assembly

## Goal
Turn the boundaries from task 07 into a final, contiguous list of `Segment`s with clean cut points and titles. Then wrap it in a `SplitPlan`.

## Scope
Put this in `concert_splitter/decide/segments.py`, with one entry point:

```
build_plan(job, priors, signals, boundaries, duration_s, settings) -> SplitPlan
```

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

## Acceptance criteria
- A property test checks contiguity and coverage for random boundary sets.
- Each gap policy produces the expected cut positions on a fixture.
- No segment is shorter than `min_song_s`, unless it is banter or the true intro or outro.
