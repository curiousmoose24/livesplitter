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

## 14d — Local LLM tiebreaker
- Point it at an OpenAI-compatible endpoint, such as LM Studio on the LAN. The URL and model go in config.
- Call it only for ambiguous cases: segments below 0.5 confidence, setlist count mismatches, or song-versus-jam questions.
- **Input:** the candidate segments (start, end, length), the setlist entries with expected durations, banter snippets, and fingerprint votes. Send compact JSON.
- **Output:** a strict JSON schema assigning titles and kinds, with a short justification per change. Validate it with pydantic. If the JSON is invalid, ignore it and log it.
- It may relabel segments or merge or split them only within existing candidate boundaries. It never invents cut times.

## Acceptance criteria
- Each booster shows a measurable improvement on the eval set before it is enabled by default.
- With any booster disabled or failing, the pipeline output is identical to running without it.
