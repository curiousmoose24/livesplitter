# Task 06 — Musical-change and energy signals

## Goal
Catch boundaries that have no applause, such as songs that run straight into each other or segues. Use structural novelty plus tempo, key and loudness changes.

## Scope
Put this in `concert_splitter/signals/structure.py`, with one entry point: `structure_signals(assets, settings) -> SignalSet`. Every output goes on the shared 0.1 s grid.

1. **Features:** compute chroma (CQT) and MFCC with librosa, then beat-synchronize or average them into 0.5 s blocks.
2. **Novelty**
   - Build a self-similarity matrix and compute a Foote checkerboard novelty curve.
   - Use a multi-scale kernel at about 8 s and about 30 s, then combine the two curves.
   - Normalize the result to 0–1 and emit it as `novelty`.
3. **Tempo change:** track local tempo over a 10 s window. Emit `tempo_change` as the absolute log-ratio between adjacent windows, normalized.
4. **Key change:** estimate key per window with a Krumhansl-profile chroma correlation. Emit `key_change` as 1 − correlation between adjacent windows.
5. **Energy**
   - Emit `rms_db` as RMS in dB, smoothed.
   - Emit `energy_dip` as the local minimum depth relative to a 20 s rolling median, normalized to 0–1.
6. **Silence:** emit `silence` as a 0/1 mask from ffmpeg `silencedetect`, with configurable `-35 dB` and `d=0.5` thresholds. Parse its stderr.
7. **Caching:** cache the results as `.npz`, the same way as task 05.

## Acceptance criteria
- On a synthetic fixture where two tone "songs" differ in key and tempo and are joined with no gap, `novelty` or `key_change` peaks within ±2 s of the join.
- A 2-hour file finishes on CPU in a reasonable time. Log the duration and avoid O(n²) memory: compute the self-similarity matrix in bands or downsample before building it.

## Implementation notes
- Kernel sizes (8 s, 30 s) are full widths: half before the boundary, half after. Each scale is compressed with `tanh(x / p99)` so that peaks keep their shape instead of being clipped flat.
- `tempo_change` folds octave errors (×2, ×½ count as no change), is weighted by the beat clarity of both windows, and is box-smoothed over the 10 s window, so that the step shows up as a peak at the join.
- `key_change` is `(1 − r) / 2` over the 24 key-correlation vectors of the 15 s windows on either side. It is weighted by key strength (best correlation × chroma peakiness), so applause and noise give no key change.
- `silence` thresholds are `CS_SILENCE_THRESHOLD_DB` and `CS_SILENCE_MIN_S`.
- On CPU, a 2-hour show takes about 18 s with 4 feature threads, about 430 MB above the import baseline.

**Addendum — `level_db`:** the frame power in dBFS per 0.1 s frame, unsmoothed (`rms_db` is smoothed over 0.5 s), so task 08 can find where a song's last sound stops to the frame. Structure cache version 2.
