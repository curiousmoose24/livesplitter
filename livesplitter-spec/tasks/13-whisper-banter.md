# Task 13 — Whisper banter detection (Phase 3)

## Goal
Use stage speech to sharpen the boundaries and recover song titles. This helps most when no setlist exists.

## Scope
Put this in `concert_splitter/signals/banter.py`.

1. **Choosing what to transcribe.** Transcribe only speech-heavy stretches: regions where task 05's `speech > 0.5` for at least 2 s, padded by 1 s on each side. Never run Whisper on the whole concert, because it is slow and hallucinates over music.
2. **Transcription.**
   - Use faster-whisper with `small` or `medium` as a config value, on CUDA if available.
   - Already in the image (task 12): the `whisper` extra and CTranslate2's cuBLAS/cuDNN via `LD_LIBRARY_PATH`. On the GTX 1080 use `compute_type="int8_float32"` or `"float32"`; Pascal has no float16. `signals.device.whisper_problem()` says why CUDA is unusable.
   - Use VAD filtering.
   - Use word timestamps.
3. **Emitted signals:**
   - `banter` — a 0/1 mask of the regions that were actually transcribed with confident text.
   - `cue_phrase` — spikes at phrases that typically come right before a song starts:
     - "this next one", "this one's called", "this is a song", "here's", "this song is"
     - "one two three four", count-ins
   - `cue_phrase` also spikes at phrases that typically come right after a song ends: "thank you", "thanks", "goodnight".
   - Keep both phrase lists in config, with multilingual support optional.
4. **Title hints.**
   - Extract the candidate title after phrases like "this one's called X" or "this is X".
   - Fuzzy-match it (rapidfuzz) against the priors' entries.
   - If there are no priors, use it as the segment title, with lower confidence and the reason `"title from banter"`.
5. **Integration.**
   - Add `cue_phrase` to the evidence curve in task 07 with weight `w_cue`, default 0.15.
   - Add title hints to task 08's title assignment.
   - When a hint matches an entry at a different position than the DP chose, lower that boundary's confidence and add a reason.

## Acceptance criteria
- On a fixture with TTS-generated speech ("thank you, this next one is called Blue Lights") between tones, the boundary lands after the speech, and the title hint is extracted.
- Total Whisper time on a typical 2-hour show stays under 2 minutes on the GPU, because only short regions are transcribed.
