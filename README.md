# livesplitter

Splits a full concert recording (audio file, video file or YouTube link) into
individually tagged songs, with banter and applause as tracks of their own if you like.

## compose.yml

```yaml
services:
  livesplitter:
    image: ghcr.io/curiousmoose24/livesplitter:${LIVESPLITTER_TAG:-latest}
    container_name: livesplitter
    restart: unless-stopped
    environment:
      - PUID=1000
      - PGID=1000
      - TZ=${TZ:-UTC}
      - CS_DEVICE=auto              # cuda when the GPU is passed through, else cpu
      - CS_GAP_POLICY=separate_if_long  # talk of 45 s or more becomes its own Banter track
      - CS_FETCH_COMMENTS=true          # setlists from YouTube comments (slower downloads)
      - CS_UPDATE_YTDLP=true        # upgrade yt-dlp at every start
      - CS_SETLISTFM_API_KEY=${SETLISTFM_API_KEY:-}
      - CS_MUSICBRAINZ_USER_AGENT=livesplitter/0.1 ( you@example.com )
      - CS_INPUT_ROOT=/music        # the UI's "Default input folder" may also be under /music
      - CS_OUTPUT_ROOT=/music
      - CS_OUTPUT_DIR=/music/concert-staging  # until another folder is chosen in the UI
      - CS_FINGERPRINT_ENABLED=false  # AcoustID votes on titles: docs/cuts.md
      - CS_ACOUSTID_API_KEY=${ACOUSTID_API_KEY:-}
    volumes:
      - ./config:/config            # SSD: jobs.db, model weights, caches, logs
      - ./work:/work                # SSD scratch (or tmpfs: docs/docker.md)
      # host folders: set INBOX_DIR and MUSIC_DIR in .env (defaults below), then restart
      - ${INBOX_DIR:-./inbox}:/input  # the default watch folder
      - ${MUSIC_DIR:-./music}:/music  # the library: the UI's pickers browse it
    ports:
      - "8766:8765"                 # no auth: LAN/tailnet only, docs/docker.md
    labels:
      - com.centurylinklabs.watchtower.enable=false  # update deliberately (LIVESPLITTER_TAG)
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

```sh
mkdir -p ~/docker/livesplitter && cd ~/docker/livesplitter   # save compose.yml here
curl -L -o .env https://raw.githubusercontent.com/curiousmoose24/livesplitter/main/.env.example
# edit .env: INBOX_DIR, MUSIC_DIR, TZ, SETLISTFM_API_KEY
docker compose up -d     # pulls the image; models download to ./config on first use
```

Open `http://<server>:8766`. The GPU needs the NVIDIA driver and `nvidia-container-toolkit`;
without one, delete the `deploy:` block. For a smaller image without PyTorch (CPU tagger,
port 8767), use [`docker/compose.lite.yml`](docker/compose.lite.yml) instead.

**There is no authentication:** keep it on your LAN or tailnet ([docs/docker.md](docs/docker.md#security)).

## Using it

1. Drop files or links into **Add a recording** (or the watch folder, `INBOX_DIR`).
2. livesplitter finds the setlist (chapters, timestamps, YouTube comments, setlist.fm),
   listens for music, applause and stage talk, and places the cuts.
3. Check them on the review page: drag cuts, fix titles, choose whether talk and applause
   stay in the songs, then **Export**.

Albums land in `<Artist>/<YYYY-MM-DD> - <Venue>/` under the output folder, tagged, with
cover art and a cue sheet.

## Docs

- [Using it](docs/using.md): the review page, settings, command line, API
- [How the cuts are found](docs/cuts.md): setlist, banter, applause, fingerprints, settings
- [Output](docs/output.md): folders, formats, gapless cuts, beets
- [Docker](docs/docker.md): the two images, volumes, building from source, security
- Design and task plan: [`livesplitter-spec/`](livesplitter-spec/)

## Development

```sh
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126  # or /whl/cpu
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest            # -m "not slow" skips the ffmpeg/model tests
.venv/bin/ruff check .
```

The slow model tests look for the CNN14 weights in `.models/` or `$CS_TEST_MODELS_DIR`:
`.venv/bin/python -c "from pathlib import Path; from livesplitter.signals.panns import ensure_weights; ensure_weights(Path('.models'))"`.

## Third-party models and data

- PANNs CNN14 (16 kHz) by Qiuqiang Kong et al. (2020): network code adapted from
  https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT); weights from
  https://zenodo.org/records/3987831 (CC BY 4.0).
- EfficientAT mn10 (lite image) by Florian Schmid et al. (2023): code and weights from
  https://github.com/fschmid56/EfficientAT (MIT), exported to ONNX at build time.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) with OpenAI's Whisper
  models (MIT) as converted by Systran.
- Optional fingerprints: [Chromaprint](https://acoustid.org/chromaprint)'s `fpcalc`
  (LGPL 2.1), the [AcoustID](https://acoustid.org) service (free for non-commercial use),
  and the unofficial [shazamio](https://github.com/shazamio/ShazamIO) (MIT).
- Test audio: see `tests/fixtures/audio/README.md`.

## License

MIT, see [`LICENSE`](LICENSE). The third-party models and tools above keep their own licenses.
