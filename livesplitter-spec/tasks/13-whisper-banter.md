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

## Implementation notes
- **Module:** `concert_splitter/signals/banter.py`.
  - `banter_signals(assets, events, priors, settings) -> Banter(signals, hints)` runs after the signals stage, as its own `banter` stage in `pipeline.analyze`.
  - `build_plan(..., hints=())` takes the hints (task 08's interface gained the optional argument).
- **Regions:** `speech > 0.5` for ≥ 2 s, padded by 1 s, overlaps merged.
  - Audio is read per region from the analysis WAV with soundfile and resampled to 16 kHz.
- **Whisper call:** `small` by default, with `vad_filter`, word timestamps and `condition_on_previous_text=False`.
  - `compression_ratio_threshold=None`: the ratio covers the whole 30 s window, and repeated talk ("thank you, thank you") made it re-decode at higher temperatures.
- **Model:** downloads to `config_dir/models/whisper`.
  - Compute type is `int8_float32` on CUDA (Pascal has no float16) and `int8` on the CPU.
  - Whisper falls back to the CPU when `whisper_problem()` says CUDA is unusable.
  - If faster-whisper is missing or the model can't load, the stage is skipped with a warning.
  - `import torch` before CTranslate2 loads the cuBLAS/cuDNN wheels, so no `LD_LIBRARY_PATH` is needed outside the image.
- **Confident text:** `avg_logprob > -1`, Whisper's "failed" threshold.
  - `no_speech_prob` only counts with a low log-probability (Whisper's own rule), and `medium` gives 0.9 on clear speech.
  - The compression ratio is not used (see above).
- **Signals:**
  - `banter`: 1 from the first to the last word of each confident utterance.
  - `cue_phrase`: Gaussian bumps (σ 1 s). Height is the phrase's mean word probability × (1 − mean `music` under it), so sung phrases count little.
    - Before-phrases bump at the end of the talk run (pauses < 2 s join): the song starts there.
    - After-phrases bump where they are said.
  - `gap_score` is raised to 1 − `music` over `banter`, so talk over the band (mid-song "sing it!") opens no gap. Task 05 weighs speech at 0.5 against music, so talk after the applause scored ~0.4. The gap then ended at the applause, and the cut landed before "this next one is called…".
- **Phrase matching:** whole words, case and punctuation ignored ("1-2-3-4!" matches "1 2 3 4").
  - Phrase lists are in config (`banter_cue_before` / `banter_cue_after`; add other languages there, with `whisper_language` empty to detect).
- **Evidence (task 07):** `cue_phrase` is *added* to `b(t)` with weight 0.15 instead of averaged in (`align.ADDITIVE`).
  - Averaged in, it diluted every other signal by 1/1.15 wherever nothing was said. That made the cue bump at the talk's end look like a rival peak, and lowered every cut's confidence by ~0.1–0.2.
- **Task 08 changes:**
  - No cut inside a run of talk (`talk_mask`, pauses < 2 s bridged): the snap window moves past the talk (cut at the gap's end) or before it (at its start).
  - A hint belongs to the song where music next starts after it (+5 s), under every gap policy. Of several hints, the best-matched one wins; on a tie, the later one.
- **Title hints:** named patterns ("called/titled/named X") and loose ones ("this is X", "here's X") are both in config.
  - The title runs to the sentence's end, at most 8 words; all-lowercase titles are title-cased.
  - Matching against setlist entries uses rapidfuzz `ratio`, ≥ 85. A named hint compares the entry against its first k−1…k+1 words, ignoring trailing chatter. A loose hint must match whole, so "this is one more song" is not the song "One".
  - Loose hints without a match are dropped.
- **Using the hints:**
  - A song with no setlist entry and a named (or matched) hint takes that title, with confidence × 0.75 and reason `"title from banter"`.
  - A hint for the same entry adds `"title confirmed by banter"`.
  - A hint for another entry multiplies the cut before the song by 0.6, with a reason. Titles stay in setlist order.
- **Cache:** the transcript is cached in `banter.json` next to the analysis WAV, keyed by WAV hash, model, compute type, language and regions. A re-run with new priors only redoes the matching.
- **Fixture:** `tests/fixtures/audio/speech_tts.opus`, synthesized with Piper's public-domain LJ Speech voice.
  - `tests/signals/test_banter_model.py` (slow; needs CNN14 and the Whisper model in `.models/`) covers the acceptance criterion with and without a setlist: the cut lands between the last word and the music, and the title is "Blue Lights".
- **Measured on the GTX 1080:**
  - Synthetic 117 min show: 24 talk breaks, 5.8 min of varied TTS talk.
  - Banter stage: 12 s with `small`, 27 s with `medium`, model load included.
  - All 23 cuts landed after the talk; boundary confidence 0.64–0.91 (0.57–0.68 without banter).
  - 17 songs were titled from banter, each with the title announced before it.
- **CPU fallback:** the banter stage on the same show took 47 s on the i5-12400F, with `small` at int8.
- **In the image:** the GPU was passed through, with `PUID` 1001 and an empty `/config/models/whisper`.
  - Whisper `small` downloaded there as 1001:1001 and ran on CUDA at `int8_float32`.
  - The TTS fixture show exported as `01 - Track 01.flac` and `02 - Blue Lights.flac`.

**Addendum — long talk (radio sessions, interviews):** a run of transcribed talk with no
music under it, at least `banter_separate_min_s` long (pauses < 5 s joined), is no part of
any song (`segments.long_talk`).
- Without studio lengths, alignment assumes similar song lengths. The cut evidence is high all through the talk, so the cut landed wherever it best evened the lengths out. On a KEXP session that was 21 s into an 11-minute interview; the rest of the interview went into the next song.
- **Alignment** (`decide/talk.align_around_talk`):
  - Each block is cut out of the signals except a 5 s stub at either edge, which keeps it a visible gap.
  - Known starts are moved with the excision, and the setlist is aligned over the music.
  - A cut that lands in a block's stubs maps back to the block's middle.
- **Task 08:** each block is one gap, however long its sentences pause (`gap_mask` alone split the interview at every 1 s dip). The gap policy then applies as usual: `separate_if_long` makes it a banter segment, and `to_previous` keeps it at the end of the song before it.
- **Measured on the KEXP session:** 4 songs, no MusicBrainz lengths.
  - Before: cuts at 508.9 / 1011.5 / 1406.8 s.
  - After: 230.1 / 488.1–1155.0 (banter) / 1347.5–1406.8 (banter), which matches the transcript.
  - Tiny Desk (no long talk): unchanged.
- `compose.yml` uses `separate_if_long`.

**Addendum — spoken intros:** a recording that opens with at least 5 s of transcribed talk before the music ("You're listening to KEXP… I'm Cheryl Waters…") gets that opening as its own banter segment titled "Intro", however short.
- The cut snaps where the music starts, and never inside the talk.
- Less talk than that (a count-in alone, applause, tuning) stays with the first song, as before. Openings over 60 s without music were already their own segment.
- `cs resplit` reads "Intro" back as banter.
- On the KEXP session: Intro 0–15.7 s (last word at 15.1 s), then Dylan Thomas. Tiny Desk (no intro) is unchanged.

**Addendum — spoken outros:** the same applies at the end. At least 5 s of transcribed talk after the music ("…live on KEXP. Thank you all so much") becomes a banter segment titled "Outro". Talk that began before the last cut (the singer talking over the last song and on) is no outro to cut before: the cut goes where the music ends.
- The cut goes at the quietest point within 1 s before the first word, so the applause stays with the song that earned it.
- If the first word comes more than 60 s after the music ends, the cut goes where the music ends, as before.
- The cuts at both ends take their confidence from the music *or* the talk changing there (the larger of the two contrasts). Music alone rated the KEXP intro cut 0.62, and it pulled Dylan Thomas down with it.
- On the KEXP session: Intro 0–15.7 s (0.95), Outro from 1747.8 s, just before "Nicely done" at 1748.4 s (0.94). Easy/Lucky/Free keeps its applause.

**Addendum — short spoken gaps:** under `separate_if_long`, a gap with at least `banter_separate_talk_s` (5 s) of transcribed talk is its own banter segment however short (KEXP's "That sounds so good, it's Better Oblivion Community Center, live on KEXP." between two songs: 6 s). It starts in the first quiet after the song's last sound (`first_quiet`, on task 06's unsmoothed `level_db`): from where the music stops, the song's sound runs on while the tagger still hears some music (≥ 0.1) or the applause it earned (≥ 0.5) in a frame 10 dB over the quiet, through pauses under 1 s (a last note after a breath), and the cut is the first frame within 3 dB of the quietest before the first word. Breaths, mouth noise and clicks Whisper doesn't transcribe are the banter's (KEXP: Dylan Thomas ends at 3:41.8, Didn't Know What I Was in For at 8:07.1, Little Trouble at 22:25.3, each before the announcer's noise). The music is looked for up to 60 s before the first word, so the band getting settled after the applause is banter too (Tiny Desk: Dylan Thomas ends at 3:24.2, after its applause, not at 3:47.8 before the band introductions). This applies to long banter too; it ends where the music comes back, if that is within 20 s (`SPOKEN_LOOKAHEAD_S`), at the quietest point between its last word and the music, never inside talk, so the quiet and any more talk before the song are banter too. A long banter (the interview) ends the same way: a laugh after the last word, which has no transcript, is banter (KEXP 19:15 → 19:17.5), and a song that rises out of the quiet before the tagger calls it music is not cut into (23:28.0, in the silence) (Tiny Desk's band introductions: 227.8–254.3 s). A quick "thank you" (under 5 s) stays with its song; `banter_separate_talk_s = 0` turns this off.
