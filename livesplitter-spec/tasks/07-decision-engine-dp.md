# Task 07 — Decision engine: boundary alignment (DP)

## Goal
Choose the song boundaries by aligning the priors (song count, order, expected lengths, any known starts) against the combined signals.

Treat this as an optimization problem. Do not use single-threshold rules such as "cut wherever applause > 0.7".

## Scope
Put this in `concert_splitter/decide/align.py`, with one entry point:

```
align(priors, signals: SignalSet, duration_s, settings) -> list[Boundary]
```

### Step 1: Boundary evidence curve
Combine the signals into a single 0–1 curve `b(t)` with configurable weights:
```
b(t) = w_gap·gap_score + w_nov·novelty + w_tempo·tempo_change
     + w_key·key_change + w_dip·energy_dip + w_sil·silence
```
Normalize the result to 0–1. Start the weights at gap 0.4, novelty 0.2, tempo 0.1, key 0.1, dip 0.1, silence 0.1. Keep them in config so they can be tuned later (task 14).

### Step 2: Candidate cuts
Use peak-picking on `b(t)`:
- minimum distance between peaks: 20 s
- keep the top K, where K = max(3·N, 60)

Always include `0` and `duration_s` as the start and end points.

### Step 3: Mode A, N songs known (priors have entries)
Run dynamic programming over the candidates to choose exactly N−1 interior cuts in order. Minimize:

```
cost = Σ_cuts −log(ε + b(cut))
     + λ_len · Σ_segments length_penalty(seg_len, expected_i)
     + λ_known · Σ_i |cut_i − known_start_i|   (only where known_start_s is set)
```

- `length_penalty` is the squared log-ratio of the segment length to its expected length.
- Inside `±duration_tolerance` the penalty is soft. Outside it, the penalty grows steeply.
- If `expected_i` is unknown, the length penalty is 0 for that segment, but the `min_song_s` floor still applies.

When `complete_timestamps` is true, run the DP only within ±15 s windows around each known start. That makes it a refinement, not a search.

Complexity has to stay manageable: about O(K²·N) with K ≤ about 200.

### Step 4: Mode B, no priors
Run penalized change-point selection:
- The same per-cut cost as Mode A.
- A constant penalty `β` per cut.
- Minimum segment length `min_song_s`.

Use DP or PELT over the candidates. Choose `β` so the typical cut count for a 2-hour show lands around 15–25. Keep it in config.

### Step 5: Confidence
Give each chosen boundary a confidence that combines:
- the peak height, `b(cut)`
- how much better the chosen candidate is than the runner-up within ±30 s (the margin)
- agreement with `known_start_s`, if present

Map the combination into 0–1 with a logistic function. Record `reasons`, for example `["applause 0.91","novelty peak","matches chapter 4"]`.

## Acceptance criteria
- Synthetic test: a 10-song fixture with gaps, given N=10, recovers every boundary within ±3 s.
- The same test with N unknown recovers at least 8 of 10.
- A segue test (two songs joined with no applause) is found through novelty, tempo or key.
- Expected durations that are wrong by 50% still give correct cuts when the signals are strong. The length prior must not dominate.
- On a 2-hour, 20-song input, the run takes under 10 s.

## Implementation notes
- `align` returns the interior cuts only. 0 and `duration_s` are implied, and task 08 builds the segments from them.
- The weights live in config as `align_weights`, a dict keyed by signal name, e.g. `CS_ALIGN_WEIGHTS='{"gap_score":0.4,...}'`. Task 13 adds `"cue_phrase": 0.15` there. `b(t)` is the weighted mean over the signals that are present, except that sparse signals (`cue_phrase`, 0 wherever nothing was said) are added on top with their weight rather than averaged in, so they never dilute the others.
- Candidates are the top-K peaks of `b`, the known starts, and the song starts implied by the expected lengths. A 30 s grid is added only when there are too few of these.
- Expected lengths are rescaled so that together they fill the recording, clamped to ×0.5–×2. Live versions run long, and segments also hold the applause, so only the relative lengths are trusted. The length penalty is the squared log-ratio, plus `2×` the squared excess beyond `±duration_tolerance`, times `align_lambda_len = 0.6`. On simulated shows this rejects a strong mid-song crowd cheer in favor of a weak segue, and still places every cut correctly when per-song durations are off by up to ±50%.
- `min_song_s` is a large finite penalty rather than infinite, so there is always a solution.
- With a setlist, even a recording shorter than `2·min_song_s` is cut. With complete timestamps, a timestamp whose ±15 s window holds no candidate (e.g. past the end of the audio) frees only its own cut. If the windows still can't be satisfied, alignment falls back to a free search.
- Mode B: a cost made only of positive per-cut terms would always choose zero cuts. So a candidate that is not cut also costs `−log(ε + 1 − b)`, and every cut adds `β` (`align_beta = −0.5`). Segments over 600 s pay the length penalty. On simulated 2-hour, 20-song shows this gives 17–19 cuts with 0–2 false ones. Lowering `β` finds more segues, but also adds more false cuts.
- Confidence is the logistic of `−2 + 4·b + 4·margin + 1.5·agreement`. The margin is measured over the best rival within ±30 s, outside the cut's own bump (where `b` stays above half the peak). Agreement is +1 within 5 s of a known start and −1 beyond 15 s.
- An alignment takes milliseconds for a 2-hour show.
