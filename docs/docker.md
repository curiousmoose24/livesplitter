# Docker

## The two images

| | `livesplitter` | `livesplitter-lite` |
|---|---|---|
| Sound tagger | PANNs CNN14 on PyTorch, GPU | EfficientAT mn10 on ONNX Runtime, CPU |
| Image size | ~13 GB | ~5 GB |
| Tagging 16.5 min of audio (GTX 1080, i5-12400F) | 6–8 s, ~1 GB GPU memory | ~40 s, 6 cores, 4.4 GB RAM |
| Compose file | `compose.yml` (port 8766) | `docker/compose.lite.yml` (port 8767) |

Both run Whisper on the GPU when one is passed through, and both cut about equally well.
With a usable NVIDIA GPU the main image is lighter on the machine; without one, use lite.
Model weights are not in the main image: they download to `/config/models` on first use.

## Host

The GPU needs the NVIDIA driver and `nvidia-container-toolkit`
(`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`).
Without a GPU, delete the `deploy:` block: the log then shows `"device": "cpu"` and jobs
still complete, more slowly.

```sh
# media folders first, owned by PUID:PGID (Docker would create them as root)
install -d -o 1000 -g 1000 ./inbox ./music/concert-staging   # or your INBOX_DIR, MUSIC_DIR
docker compose up -d
docker logs livesplitter | grep '"compute"'   # "device": "cuda"
docker exec livesplitter cs check            # JSON report; exit 1 if the GPU is unusable
```

## Volumes and folders

- `/config`: `jobs.db`, model weights, caches, logs and `settings.json`. Keep it on an SSD
  (SQLite on a copy-on-write array is slow).
- `/work`: scratch for the analysis WAV, downloads and review previews; give it a few GB.
  It can be a tmpfs (`tmpfs: - /work:size=8g`) if RAM allows.
- `/input` (`INBOX_DIR`): the watch folder. `/music` (`MUSIC_DIR`): the library; albums go to
  `CS_OUTPUT_DIR` (`/music/concert-staging`) until the UI picks another folder.

The entrypoint runs the service as `PUID:PGID` (default 1000:1000) and only chowns
`/config` and `/work`, never the media folders. `UMASK` defaults to 022.

## Behaviour

- **Idle GPU:** once the queue is empty the models are unloaded (~100 MB of GPU memory
  stays). `CS_KEEP_MODELS_LOADED=true` keeps them loaded.
- **yt-dlp** is upgraded at every start (`CS_UPDATE_YTDLP=true`); offline, the installed
  version stays.
- **Updates:** Watchtower skips the container (its label in `compose.yml`). Pick the version
  with `LIVESPLITTER_TAG` in `.env` and `docker compose pull && docker compose up -d`.

## Building from source

From a checkout, `docker compose up -d --build` builds the image instead of pulling it.
The build fails if PyTorch has no kernels for an sm_61 (Pascal) GPU (`cs check --build`);
newer CUDA builds drop Pascal, so test before raising `TORCH_VERSION` or `TORCH_INDEX`. For
a CPU-only host, build with
`--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu --build-arg REQUIRE_SM61=false`.

Each version tag (`v0.1.1`) builds and publishes both images to GitHub Container Registry
(`.github/workflows/images.yml`).

## Security

**There is no authentication.** Keep the UI on your LAN or tailnet, behind a reverse
proxy, and never expose it to the internet directly; if it must be reachable from
outside, put it behind the proxy's SSO (e.g. Authelia or Authentik forward auth).

Ports published by Docker bypass UFW, so a UFW rule alone does not keep the port off the
internet. Bind it to the LAN or tailnet address in `compose.yml`, e.g.
`"192.168.1.10:8766:8765"` or `"100.x.y.z:8766:8765"` (or `127.0.0.1` when the proxy runs
on the same host), then allow it for the LAN or tailnet only, e.g.
`sudo ufw allow from 192.168.1.0/24 to any port 8766 proto tcp` and
`sudo ufw allow in on tailscale0 to any port 8766 proto tcp`.
