# Task 12 — Dockerfile, Compose, GPU

## Goal
Ship the service as a single image that runs on the home server's GTX 1080, falls back to CPU, and follows the house Compose conventions.

## Scope
Put this in `docker/`.

1. **Base image:** start from `nvidia/cuda:<12.x>-cudnn-runtime-ubuntu22.04`, or from `python:3.11-slim` plus the CUDA wheels.
   - **Pascal check, do this first:** the GTX 1080 is compute capability sm_61, and recent PyTorch CUDA builds have been dropping Pascal-era cards. Pin a torch and CUDA wheel combination that still ships sm_61 kernels.
   - Verify this in the image with `torch.cuda.get_arch_list()`, and fail the build check if no kernels run on sm_61. Note from task 05: builds list `sm_60`, not `sm_61`, and sm_60 kernels run on sm_61 (same major version). torch 2.14.1+cu126 works on the GTX 1080. Use `livesplitter.signals.device.cuda_problem()`, which applies that rule.
   - Do the same check for faster-whisper's CTranslate2 build. It is used in task 13.
2. **System packages:** `ffmpeg` and `flac`.
   - Install yt-dlp with pip and upgrade it on container start (`CS_UPDATE_YTDLP=true`), because YouTube breaks old versions.
3. **User:** run as a non-root user mapped to `PUID`/`PGID` through an entrypoint script, using the linuxserver pattern or `gosu`.
4. **Volumes:**
   - `/input` — watch folder (the host folders of both media mounts come from `.env`: `INBOX_DIR`, `MUSIC_DIR`)
   - `/music` — the music library. Albums go to `CS_OUTPUT_DIR` (default `/music/concert-staging`); the UI can pick another folder under `CS_OUTPUT_ROOT=/music` (was a `/output` mount of the staging folder)
   - `/config` — the database, model weights, cache and logs. Put this on the SSD.
   - `/work` — scratch space. Can be tmpfs or the SSD.
5. **Entrypoint:**
   - `cs serve` by default.
   - Health check against `GET /health`.
6. **`compose.yml` example**, intended for `~/docker/livesplitter/compose.yml`:
   ```yaml
   services:
     livesplitter:
       image: livesplitter:latest
       build: .
       container_name: livesplitter
       restart: unless-stopped
       environment:
         - PUID=1000
         - PGID=1000
         - TZ=UTC
         - CS_DEVICE=auto
         - CS_GAP_POLICY=to_previous
         - CS_SETLISTFM_API_KEY=${SETLISTFM_API_KEY}
         - CS_MUSICBRAINZ_USER_AGENT=livesplitter/0.1 ( you@example.com )
       volumes:
         - ./config:/config
         - ./work:/work
         - ${INBOX_DIR:-/srv/music/concert-inbox}:/input
         - ${MUSIC_DIR:-/srv/music}:/music  # CS_INPUT_ROOT=CS_OUTPUT_ROOT=/music, CS_OUTPUT_DIR=/music/concert-staging
       ports:
         - "8765:8765"
       deploy:
         resources:
           reservations:
             devices:
               - driver: nvidia
                 count: 1
                 capabilities: [gpu]
   ```
   - Document that the host needs `nvidia-container-toolkit`.
   - Document that UFW needs a rule for port 8765, LAN or tailnet only.
7. **Image size:** keep it reasonable. Use a multi-stage build, don't download model weights at build time, and add a `.dockerignore`.

## Acceptance criteria
- `docker compose up` starts the service, and `/health` returns OK.
- With the GPU passed through, the logs show `device=cuda` and the sm_61 check passes. Without it, the logs show `device=cpu` and jobs still complete.
- Output files are owned by `PUID:PGID`.

## Implementation notes
- **Files:** `compose.yml` and `.env.example` in the service folder (`~/docker/livesplitter/`, the house layout), `docker/Dockerfile`, `docker/entrypoint.sh`, `docker/healthcheck.py`, `.dockerignore`, and the README "Docker" section.
- **Base image:** `python:3.14.7-slim-trixie`, with Debian's ffmpeg/flac and gosu. Deno comes from `denoland/deno:bin-2.9.7`; yt-dlp needs a JS runtime for YouTube.
- **Torch:** pinned to `torch==2.14.1` from the cu126 index. It ships sm_50–sm_90 kernels; sm_60 code runs on sm_61.
  - `cs check --build` runs in the build stage and fails the build if no kernel or PTX runs on sm_61.
  - The check reads `torch._C._cuda_getArchFlags()`, so it needs no GPU.
  - CPU-only image: `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu --build-arg REQUIRE_SM61=false`.
- **faster-whisper:** the `whisper` extra (CTranslate2 4.8.2) is installed now, so task 13 needs no image change.
  - It uses torch's cuBLAS/cuDNN wheels via `LD_LIBRARY_PATH`. That path hard-codes `python3.14`.
  - On the GTX 1080, CTranslate2 offers `float32`, `int8` and `int8_float32`; there is no float16 on Pascal.
- **`cs check` at runtime:**
  - Prints the compute report as JSON: device, archs, capability, CTranslate2 compute types.
  - Exits 1 if a GPU is present but unusable, by torch or by CTranslate2.
  - `cs serve` logs the same report at start, as the `compute` message.
- **Entrypoint (runs as root):**
  - Upgrades `yt-dlp[default]` when `CS_UPDATE_YTDLP=true` (20 s timeout, tolerates being offline).
  - Remaps `app` to `PUID`/`PGID`.
  - Chowns only `/config` and `/work`, and only when their top-level owner differs. The media volumes are never touched.
  - Applies `UMASK` (default 022), then execs `gosu app`. With compose `user:` it skips the remap.
- **Health check:** `/health` must report status ok with both the worker and the watcher alive.
- **Compose:**
  - `CS_SETLISTFM_API_KEY=${SETLISTFM_API_KEY:-}`; a blank key is treated as unset in `config.py`.
  - The Watchtower label disables updates, because the image is built locally.
- **Build:** this host's Docker has no buildx, so the Dockerfile avoids BuildKit-only features such as cache mounts.
- **Image size:** 4.35 GB compressed, 12.8 GB on disk; almost all of it is the CUDA wheels.
- **Verified on the GTX 1080 host:**
  - With the GPU: `/health` ok; compose health `healthy`; `device=cuda`, `sm_61`; `whisper_problem: null`.
  - Ownership: with `PUID`/`PGID=1001`, the exported FLACs, cue and plan were owned by 1001:1001, and the source moved untouched to `.done/`.
  - Without the GPU: `device=cpu`, and a 797 s synthetic show split and exported in 3 min 14 s.

**Addendum — the lite clone:** `docker/Dockerfile.lite` builds the same app without PyTorch: an export stage (CPU PyTorch, EfficientAT pinned, its weights checksummed) leaves only `/opt/models/mn10_as.onnx`; the venv has the project's dependencies but torch, ONNX Runtime, and `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` (the versions the main image's torch brings, which run Whisper's CTranslate2 on the GTX 1080). `signals/device.py` works without torch (CUDA is CTranslate2's to report). The clone is its own compose project, `~/docker/livesplitter-lite` (port 8767, its own config, work, watch folder `./inbox` and output `/music/concert-staging-lite`), built from `../livesplitter`. Its service is defined in this repo, `docker/compose.lite.yml`; `~/docker/livesplitter-lite/compose.yml` only includes it (`include:` with `project_directory: .`, so its relative paths are that folder's).
