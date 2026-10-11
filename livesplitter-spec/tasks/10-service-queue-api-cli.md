# Task 10 — Service: job queue, API, watch folder, CLI

## Goal
Make the pipeline something you can run: submit jobs by URL, by dropping a file in a folder, or from the CLI, and have them processed one at a time.

## Scope
Put this in `concert_splitter/service/`.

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
