# livesplitter — project context

A Docker container that takes a full concert recording and splits it into individual songs. It labels each song with metadata and exports the songs to a folder.

**Inputs:** audio files (mp3, flac), video files (audio extracted with ffmpeg), and YouTube links (fetched with yt-dlp).

## Core principle
Finding where songs start and end is the hard part. Everything else is plumbing.

- Gather every cheap clue about the setlist first: chapters, timestamps, setlist.fm, studio durations.
- Then use audio analysis to place the exact cut points.
- Never rely on raw-audio heuristics alone, and never use single-threshold rules.

## How to use these task files
- Tasks are numbered in build order: `01` … `14`.
- Do one task per session.
- Each task lists its scope, the interfaces it must honor, and acceptance criteria.
- Don't change a shared interface (from `01`) without updating every task file that references it.

**Phases:**
- MVP = tasks 01–10 and 12.
- Phase 2 = task 11 (review UI).
- Phase 3 = task 13.
- Phase 4 = task 14, optional, only if accuracy falls short.

## Tech stack
- Python 3.11+ with type hints throughout. Use `pydantic` for models and config.
- Tooling: ffmpeg, yt-dlp, librosa (essentia optional), torch, faster-whisper, mutagen, FastAPI, wavesurfer.js (UI).
- Tests: pytest. Keep small fixture audio under `tests/fixtures/`. Generate synthetic fixtures (tones, noise bursts standing in for applause) rather than committing copyrighted audio.

## Repo layout (target)
```
livesplitter/
  models.py        # shared dataclasses / pydantic models (task 01)
  config.py        # settings (task 01)
  ingest/          # task 02
  priors/          # tasks 03, 04
  signals/         # tasks 05, 06, 13, 14
  decide/          # tasks 07, 08
  export/          # task 09
  service/         # task 10 (queue, API, watch folder, CLI)
  ui/              # task 11
docker/            # task 12
tests/
```

## Deployment environment
- **Host:** home server running CachyOS. CPU i5-12400F, GPU GTX 1080 (Pascal, compute capability sm_61).
- **Docker:** Docker Compose v2. Follow the house pattern:
  - `restart: unless-stopped`
  - `PUID`/`PGID` 1000
  - `TZ` from `.env` (the image's default: UTC)
  - compose file at `~/docker/<service>/compose.yml`
- **Storage:** media lives on a BTRFS RAID1 array. Keep SQLite and other config/state on the SSD config volume, never on the array, because copy-on-write causes latency.
- **Downstream:** output feeds a Navidrome music library. Contiguous, gapless cuts matter.

## Global conventions
- **Timeline:**
  - All times are float seconds from the start of the source.
  - Frame-level signals use a fixed hop of **0.1 s (10 frames/s)**.
  - The constant is `FRAME_HOP_S` in `config.py`.
- **Re-encoding:** never re-encode the source more than once.
  - Analysis uses a separate mono WAV.
  - Final cuts come from the original stream.
- **Determinism:** every pipeline stage is a pure-ish function from inputs to models, so it can be tested without Docker.
- **Logging:** use structured logging (`logging` + JSON formatter). Every stage logs its timing and key decisions.
