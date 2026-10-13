# Task 10 — Service: job queue, API, watch folder, CLI

## Goal
Make the pipeline something you can run: submit jobs by URL, by dropping a file in a folder, or from the CLI, and have them processed one at a time.

## Scope
Put this in `livesplitter/service/`.

1. **Job store:** SQLite at `config_dir/jobs.db`. It must live on the SSD config volume, never on the BTRFS media array.
   - Use WAL mode.
   - Use a single writer.
   - Job statuses: `queued → ingesting → analyzing → awaiting_review → exporting → done | failed`.
2. **Worker:** a single background worker, so the GPU is never shared. It runs `pipeline.run`. Then:
   - If `auto_export_min_confidence` is set and every boundary is above it → export straight away.
   - Otherwise → set the status to `awaiting_review`. Task 11 handles review.
   - Until task 11 exists, a `--auto` flag forces export.
3. **Watch folder:** poll `input_dir` every 10 s (use `watchdog` or plain polling). A new file that hasn't changed size for 30 s becomes a job. When the job finishes, move the processed file to `input_dir/.done/`, or to `.failed/`.
4. **REST API (FastAPI):**
   - `POST /jobs` with `{source, overrides?}`
   - `GET /jobs`
   - `GET /jobs/{id}` — returns the plan when it's ready
   - `POST /jobs/{id}/plan` — submit an edited plan (used by task 11)
   - `POST /jobs/{id}/export`
   - `DELETE /jobs/{id}`
   - `GET /health`
5. **CLI (typer):**
   - `cs split <source> [--artist ... --date ... --venue ...] [--auto] [--out DIR]` — runs inline, without the service.
   - `cs resplit <album_dir>` — re-exports from the saved `plan.json` or `.cue` file.
   - `cs serve` — starts the worker, the watch folder and the API.
6. **Logs:** keep a log per job at `config_dir/logs/<job_id>.log`. The API exposes it.

## Acceptance criteria
- An API test with TestClient runs a job end-to-end with the pipeline stages mocked.
- A file that is still being written is not picked up until its size stops changing.
- Restarting the service resumes `queued` jobs. Jobs that were mid-run are marked `failed` with a clear reason.

## Implementation notes
- **Store:** `JobStore`, one SQLite connection behind a lock (the single writer). WAL and `synchronous=NORMAL`. Each row holds indexed `status`/`source`/`pending` columns plus the `JobRecord` as JSON: job, assets, plan, error, `auto_export`, `export_requested`, `watch_path`, `tracks`, and `priors` (for task 11's "re-run with these priors"; consumed by the next analysis).
- **No check-then-write races:** the worker takes jobs with `claim_next()`, which marks them `ingesting` or `exporting` in the same transaction. The API's writes and deletes pass `require=not_running`, checked inside their transaction (409 on conflict). So a plan edit or delete can never land on a job the worker has started.
- **Worker:** status is `ingesting` while `pipeline.ingest` runs, then `analyzing` while `pipeline.analyze` runs, which reuses the cached ingest. A job is exported straight away when it asked for it (`auto_export`, the `--auto` equivalent) or when every boundary is ≥ `auto_export_min_confidence`. An unset threshold means never, and a plan with no boundaries at all always waits for review. Exports requested through the API run on the same worker. A failed export can be requested again. When a job is done and nothing else is pending, the worker unloads the models kept between jobs (`pipeline.release_models`: the sound-event model and Whisper, then `torch.cuda.empty_cache`), so an idle service holds no GPU memory beyond the CUDA runtime (~100 MB); the next job loads them again in a few seconds. `CS_KEEP_MODELS_LOADED=true` keeps them.
- **Watch folder:** polls every `watch_interval_s` (10 s) and needs size and mtime unchanged for `watch_stable_s` (30 s). It ignores hidden files, non-media extensions, folders and empty files. Any existing job for the same (resolved) path blocks a new one, including a finished job whose file could not be moved, which would otherwise rerun every 30 s. A file that isn't playable becomes a failed job and moves to `.failed/`. Moving a file also repoints the job's source and assets, so `cs resplit` still finds it.
- **Restart:** jobs in `ingesting`/`analyzing`/`exporting` are failed ("interrupted while analyzing: the service restarted"), and their watch files move to `.failed/`. `queued` jobs simply run.
- **API:** local sources must resolve inside `input_dir`. A plan submitted to `POST /jobs/{id}/plan` is validated with export's `check_plan` (422 if invalid) and puts the job back to `awaiting_review`; a queued job refuses it (409), since that would silently drop its re-run. `DELETE` refuses running jobs (409) and removes the work folder and log, and the `plan.json` it exported into `album_dir` (only if its `job_id` is this job's); never the album's tracks, cover or cue sheet, nor inputs. The log is at `GET /jobs/{id}/log`.
- **`cs resplit`:** finds the source via `--source`, then the job store (by `plan.job_id`), then the cue `FILE` name in `input_dir`, `.done/` and `.failed/`. It can rebuild the plan from the `.cue` when `plan.json` is gone. It replaces that album folder in place (a " (2)" copy too) and never another album: if the plan now names a different folder, the album is exported there as a new one. It uses the settings saved in the UI (export format, bitrate), like `cs split`.
- **Settings:** `CS_API_HOST`, `CS_API_PORT` (8765), `CS_WATCH_INTERVAL_S`, `CS_WATCH_STABLE_S`.
