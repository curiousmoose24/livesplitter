# Task 14 — Optional accuracy boosters (Phase 4)

Build these only if real-world accuracy after tasks 01–13 still falls short. Each one sits behind a config flag, default off, and must be measured with the evaluation harness below before it's enabled.

## 14a — Evaluation harness (build this first)
- Make `tests/eval/` a set of shows with hand-labeled boundaries, stored as `plan.json` or `.cue` files. Create them by fixing plans in the review UI.
- Add `cs eval` to report:
  - boundary precision and recall within ±3 s
  - mean absolute boundary error
  - title accuracy
  - the fraction of boundaries below 0.5 confidence
- Add a weight-tuning script: run a grid or random search over the task 07 weights and over `β`, scored against the eval set. Write the best weights back to config.

## 14b — Demucs source separation
- Use `htdemucs` on CUDA to produce a vocals stem.
- Feed the vocals stem to task 05 for speech, and to task 13, for cleaner banter detection.
- Emit `singing` (vocal energy with a music context) as an additional "inside a song" signal.
- Cache the stems in `work_dir` and delete them after export. They are large.

## 14c — Song identification by fingerprint
- Fingerprint 20–30 s windows from the middle of each proposed segment.
- Query AcoustID with Chromaprint; it matches live recordings poorly. Optionally also use shazamio, which is unofficial and can break, so isolate it and let it fail softly.
- Treat matches as votes. A match that agrees with the assigned title raises confidence. A disagreement lowers confidence and adds a reason.
- Never overwrite titles from setlist.fm or chapters on the strength of a fingerprint alone.
- Rate-limit requests and cache results.

**Implementation notes (14c):**
- `concert_splitter/signals/fingerprint.py`, run by `pipeline.analyze` after `build_plan` as the
  `fingerprint` stage ("Identify the songs") when `fingerprint_enabled`. It changes only song
  segments' `confidence`, `reasons` and (for "unlabeled" ones) `title`; cuts are untouched.
- Clips come from the analysis WAV (no re-encode). AcoustID is queried by POST so the API key
  and fingerprint stay out of URLs and logs; Shazam runs in `python -m
  concert_splitter.signals.shazam_probe` with a timeout, because shazamio's native core can
  segfault (1.1.2 does on Python 3.14). A service that fails is skipped for the rest of the job.
- Votes: weight = match score (Shazam: `fingerprint_shazam_score`), 0 below
  `fingerprint_min_score`, halved for an artist other than `priors.artist`. Agree:
  `c + (1 − c)·gain·w`; disagree: `c·(1 − loss·w)`, with a reason naming the setlist entry heard.
- A "Track NN" song is titled from a match only if it is by the show's artist or the other
  service agrees: Shazam alone named a synthetic chord as a real song in testing.
- Not yet measured: there is no eval set (14a), so it stays off by default.

## 14d — Local LLM tiebreaker
- Point it at an OpenAI-compatible endpoint, such as LM Studio on the LAN. The URL and model go in config.
- Call it only for ambiguous cases: segments below 0.5 confidence, setlist count mismatches, or song-versus-jam questions.
- **Input:** the candidate segments (start, end, length), the setlist entries with expected durations, banter snippets, and fingerprint votes. Send compact JSON.
- **Output:** a strict JSON schema assigning titles and kinds, with a short justification per change. Validate it with pydantic. If the JSON is invalid, ignore it and log it.
- It may relabel segments or merge or split them only within existing candidate boundaries. It never invents cut times.

## Acceptance criteria
- Each booster shows a measurable improvement on the eval set before it is enabled by default.
- With any booster disabled or failing, the pipeline output is identical to running without it.
