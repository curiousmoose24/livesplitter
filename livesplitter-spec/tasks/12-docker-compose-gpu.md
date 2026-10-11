# Task 12 — Dockerfile, Compose, GPU

## Goal
Ship the service as a single image that runs on the home server's GTX 1080, falls back to CPU, and follows the house Compose conventions.

## Scope
Put this in `docker/`.

1. **Base image:** start from `nvidia/cuda:<12.x>-cudnn-runtime-ubuntu22.04`, or from `python:3.11-slim` plus the CUDA wheels.
   - **Pascal check, do this first:** the GTX 1080 is compute capability sm_61, and recent PyTorch CUDA builds have been dropping Pascal-era cards. Pin a torch and CUDA wheel combination that still ships sm_61 kernels.
   - Verify this in the image with `torch.cuda.get_arch_list()`, and fail the build check if no kernels run on sm_61. Note from task 05: builds list `sm_60`, not `sm_61`, and sm_60 kernels run on sm_61 (same major version). torch 2.14.1+cu126 works on the GTX 1080. Use `concert_splitter.signals.device.cuda_problem()`, which applies that rule.
   - Do the same check for faster-whisper's CTranslate2 build. It is used in task 13.
2. **System packages:** `ffmpeg` and `flac`.
   - Install yt-dlp with pip and upgrade it on container start (`CS_UPDATE_YTDLP=true`), because YouTube breaks old versions.
3. **User:** run as a non-root user mapped to `PUID`/`PGID` through an entrypoint script, using the linuxserver pattern or `gosu`.
4. **Volumes:**
   - `/input` — watch folder
   - `/output` — the music library or a staging folder
   - `/config` — the database, model weights, cache and logs. Put this on the SSD.
   - `/work` — scratch space. Can be tmpfs or the SSD.
5. **Entrypoint:**
   - `cs serve` by default.
   - Health check against `GET /health`.
6. **`compose.yml` example**, intended for `~/docker/concert-splitter/compose.yml`:
   ```yaml
   services:
     concert-splitter:
       image: concert-splitter:latest
       build: .
       container_name: concert-splitter
       restart: unless-stopped
       environment:
         - PUID=1000
         - PGID=1000
         - TZ=UTC
         - CS_DEVICE=auto
         - CS_GAP_POLICY=to_previous
         - CS_SETLISTFM_API_KEY=${SETLISTFM_API_KEY}
         - CS_MUSICBRAINZ_USER_AGENT=concert-splitter/0.1 ( you@example.com )
       volumes:
         - ./config:/config
         - ./work:/work
         - /srv/music/concert-inbox:/input
         - /srv/music/concert-staging:/output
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
