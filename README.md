# livesplitter

Splits a full concert recording (audio file, video file or YouTube link) into
individually tagged songs. See `livesplitter-spec/` for the design and task plan.

## Development

```sh
python3 -m venv .venv
# torch: pick the CUDA build first. cu126 still runs on Pascal (GTX 1080, sm_61);
# use https://download.pytorch.org/whl/cpu on machines without an NVIDIA GPU.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest            # add -m "not slow" to skip ffmpeg/model integration tests
.venv/bin/ruff check .
```

The sound-event model weights (~360 MB) download to `config_dir/models/` on first use.
The slow model test looks for them in `.models/` (gitignored) or `$CS_TEST_MODELS_DIR`:

```sh
.venv/bin/python -c "from pathlib import Path; from livesplitter.signals.panns import ensure_weights; ensure_weights(Path('.models'))"
```

## Running it

```sh
cs split <url-or-file> [--artist X --date YYYY-MM-DD --venue Y --city Z] [--auto] [--out DIR]
cs resplit "<album folder>" [--source FILE]   # re-export after editing plan.json
cs serve                                      # worker + watch folder + API on :8765
```

`cs split` runs inline and exports when every boundary reaches
`CS_AUTO_EXPORT_MIN_CONFIDENCE` (or with `--auto`); otherwise it prints the plan and saves
it. `cs serve` processes one job at a time (the GPU is never shared). Files dropped into
`input_dir` become jobs once unchanged for 30 s and move to `input_dir/.done/` or
`.failed/` when finished. Jobs live in `config_dir/jobs.db` (SQLite, keep it on the SSD),
with a log per job in `config_dir/logs/`.

### Stage banter

Where the sound-event tagger hears speech for at least 2 s, faster-whisper transcribes
it (only there: a 2 h show with ~6 min of talk takes ~15 s on the GTX 1080 with
`small`). "Thank you", "this next one", count-ins and the like pull cuts toward the
talk's end, a cut never splits the talk, and "this one's called X" titles the next song
when there is no setlist entry for it ("title from banter"), or questions the cut before
it when the band announces a different entry. Settings: `CS_BANTER_ENABLED`,
`CS_WHISPER_MODEL` (`small`/`medium`), `CS_WHISPER_LANGUAGE` (`en`; empty to detect),
and the phrase lists `CS_BANTER_CUE_BEFORE` / `CS_BANTER_CUE_AFTER` (JSON) for other
languages. The model downloads to `config_dir/models/whisper` on first use; without
network or faster-whisper the stage is skipped.

Talk of at least `CS_BANTER_SEPARATE_MIN_S` (45 s) with no music under it is no part of a
song: an interview in a radio session, a long story between songs. The setlist is aligned
over the music without it, so it ends up between two songs, whole. With
`CS_GAP_POLICY=separate_if_long` (as in `compose.yml`) it becomes its own track titled
"Banter"; with `to_previous` (the default) it stays at the end of the song before it.
A recording that opens with talk (an announcer's "You're listening to …", at least 5 s
of it before the music) gets that as its own track, "Intro", under either policy; one
that ends with talk gets an "Outro", cut just before the first word (the applause stays
with the last song).

### Fingerprint votes (optional, off by default)

With `CS_FINGERPRINT_ENABLED=true`, a 25 s clip from the middle of each song is looked up
on [AcoustID](https://acoustid.org) (needs `CS_ACOUSTID_API_KEY`, free from
https://acoustid.org/new-application; `fpcalc` is in the image) and, with
`CS_FINGERPRINT_SHAZAM=true`, on Shazam via shazamio. A match is a vote on the title the
song already has: one that agrees raises its confidence ("title confirmed by
fingerprint"), one that doesn't lowers it and says what it heard ("fingerprint (acoustid
0.81) hears setlist entry 7 ('…')"). Titles from the setlist, chapters or banter are
never replaced; a "Track NN" song takes a match's title only if it is by the show's
artist or both services agree. Live recordings rarely match studio fingerprints, so
expect most songs to get no vote. Answers are cached in `config_dir/cache/fingerprint/`;
AcoustID gets at most 3 requests/s, Shazam one per `CS_FINGERPRINT_SHAZAM_INTERVAL_S`
(2 s). Anything failing leaves the plan as it was.

Shazam is unofficial and can break at any time, so it runs in a separate process. It is
not in the image: `pip install '.[shazam]'` (on Python 3.14, also
`pip install --no-deps shazamio-core==2.0.0`, since the pinned 1.1.2 crashes there). It
can also misidentify things: in testing it named a synthetic chord as a real song.

API: `POST /jobs {"source", "overrides"?, "auto_export"?}`,
`POST /jobs/upload?filename=…&auto_export=…` (the file as the raw body), `GET /jobs`,
`GET /jobs/{id}` (with the plan), `POST /jobs/{id}/plan`, `POST /jobs/{id}/export`,
`POST /jobs/{id}/rerun`, `DELETE /jobs/{id}`, `GET /jobs/{id}/log`, `GET /health`,
`GET`/`PUT /settings`. Local sources must be inside `input_dir`.

### Review UI

Open `http://<host>:8765/`: the job list, and a review page per job. On the list page,
drop audio/video files or links into the **Add a recording** box (or click it to pick
files, or paste a link). Files upload into `input_dir` and are handled like dropped ones:
they move to `.done/` or `.failed/` when finished. Behind a reverse proxy, raise its
upload limit (nginx `client_max_body_size 0;`, Caddy has none by default). Links can
come from any site the installed yt-dlp supports: the box names the well-known ones and how
many more there are (`GET /sources` has the whole list).

While a job runs, the list and its review page show what the worker is doing: each
stage (get the audio, find the setlist, analyze, listen to the stage talk, place the
cuts, prepare the review / export) with its time, and the current step with a count and
an estimate where one exists (bytes downloaded, seconds of audio decoded or scanned,
sound-event windows, MusicBrainz lookups, tracks tagged). `GET /jobs` and
`GET /jobs/{id}` carry it as `progress` for the running job.

On the review page:

- drag a region edge to move a cut (its neighbour follows), or nudge it by ±0.1/±1 s;
- <kbd>space</kbd> play/pause, <kbd>[</kbd> <kbd>]</kbd> previous/next cut, <kbd>c</kbd>
  play 5 s either side of the nearest cut, <kbd>s</kbd> split at the playhead,
  <kbd>Ctrl+Z</kbd> undo;
- edit titles, song/banter, and artist/date/venue/city; hover a cut for its reasons;
- **Delete** a track to leave it out of the export (an interview, a false start). The
  tracks after it are renumbered, and **Restore** brings it back;
- see the imported file and the exported tracks with their type, bitrate, sample rate,
  bit depth, channels, length and size (**Files**);
- **Save**, **Export** (a re-export replaces the job's album), or **Re-run with these
  priors**. With unchanged titles a re-run looks the setlist up again using the album
  fields; with edited titles, those songs are the setlist.

Colours: green ≥ 0.8, amber 0.5–0.8, red < 0.5 confidence. The waveform plays a small
mono preview made once per job in the work folder. The output folder (the **Output
folder** button on a job's page) and the auto-export threshold (the list page) are saved
in `config_dir/settings.json` and win over `CS_OUTPUT_DIR` and
`CS_AUTO_EXPORT_MIN_CONFIDENCE`; delete the file to go back to the environment. A new
output folder applies to the next export; albums already written stay.

**The API and UI have no authentication.** Keep them on the LAN or tailnet, behind the
reverse proxy, and never publish port 8765 directly. If they must be reachable from
outside, put them behind the proxy's SSO (e.g. Authelia or Authentik forward auth).

## Docker

One image (`docker/Dockerfile`): Python 3.14, torch 2.14.1+cu126, ffmpeg, flac, deno
(for yt-dlp's YouTube support) and faster-whisper. It takes about 13 GB on disk, mostly CUDA
libraries. It runs on the GPU when one is passed through and on the CPU otherwise. Model
weights are not in the image; they download to `/config/models` on first use.

Host requirements: the NVIDIA driver and `nvidia-container-toolkit`
(`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`).

```sh
# media folders first, owned by PUID:PGID (Docker would create them as root)
install -d -o 1000 -g 1000 ./inbox ./music/concert-staging   # or your INBOX_DIR, MUSIC_DIR
cd ~/docker/livesplitter && cp .env.example .env    # folders and API keys, see below
docker compose up -d --build
docker logs livesplitter | grep '"compute"'   # "device": "cuda", "capability": "sm_61"
docker exec livesplitter cs check            # JSON report; exit 1 if the GPU is unusable
```

**setlist.fm API key:** shows whose recording carries no setlist are looked up on
setlist.fm, which needs a free key (https://www.setlist.fm/settings/api). Paste it in the
job list page's **setlist.fm** panel: it is checked with setlist.fm, saved in
`config/settings.json` (readable by the service's user only) and used from the next job
on, no restart. Or put `SETLISTFM_API_KEY=` in `.env`; a key saved in the UI wins over it,
and removing that one goes back to the `.env` key. The key is never shown again or logged.

- **Volumes:** `/config` holds `jobs.db`, model weights, caches and logs; keep it on the
  SSD. `/work` is scratch: it holds the analysis WAV, YouTube downloads and the review
  previews, so give it a few GB. It can be a tmpfs (`tmpfs: - /work:size=8g`) if RAM
  allows. `/input` is the watch folder. `/music` is the library: albums go to
  `CS_OUTPUT_DIR` (`/music/concert-staging`).
- **Folders:** in `.env`, `INBOX_DIR` and `MUSIC_DIR` are the server folders mounted at
  `/input` and `/music` (defaults: `./inbox` and
  `./music`, next to `compose.yml`); change them and `docker compose up -d`. Within those mounts,
  the job list page's **Folders** panel picks the **default input folder** (watched;
  uploads land there; under `CS_INPUT_ROOT=/music`, or `/input` itself) and the **default
  output folder** (under `CS_OUTPUT_ROOT=/music`; a job's page has the same picker, next
  to **Export**). Both apply at once, no restart, and are kept in `config/settings.json`.
  The pickers can create folders but can't leave their root or pick `/config` or `/work`,
  and the output folder can't be the input folder or inside it (albums would be split
  again). A file already in the old input folder finishes there: it moves to that
  folder's own `.done/` or `.failed/`.
- **User:** the entrypoint runs the service as `PUID:PGID` (default 1000:1000), so the
  albums it writes are owned by them. It only chowns `/config` and `/work`, never the
  media volumes. `UMASK` defaults to 022.
- **GPU when idle:** once the queue is empty the models are unloaded, so the idle service
  holds only the CUDA runtime (~100 MB of GPU memory) and uses no GPU. The next job
  reloads them (a few seconds). `CS_KEEP_MODELS_LOADED=true` keeps them in memory instead.
- **yt-dlp** is upgraded at every start (`CS_UPDATE_YTDLP=true`). Offline, it keeps the
  installed version.
- **GPU check:** the build fails if torch has no kernels that run on sm_61 (`cs check
  --build`). Newer CUDA builds drop Pascal, so test before raising `TORCH_VERSION`
  or `TORCH_INDEX`. Without the `deploy:` GPU block, the log shows `"device": "cpu"`
  and jobs still complete, more slowly. For a CPU-only host, build with
  `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu --build-arg REQUIRE_SM61=false`.
- **Watchtower** skips the container (label in `compose.yml`): pick the version with
  `LIVESPLITTER_TAG` and update deliberately. From a checkout, rebuild after `git pull`
  with `docker compose up -d --build`.
- **Firewall:** ports published by Docker bypass UFW (Docker writes its own iptables
  rules), so a UFW rule alone does not keep 8765 off the internet. Bind the port to the
  LAN or tailnet address in `compose.yml`, e.g. `"192.168.1.10:8765:8765"` or
  `"100.x.y.z:8765:8765"`, or to `127.0.0.1` when the reverse proxy runs on this host.
  Then allow it in UFW for the LAN or tailnet only, e.g.
  `sudo ufw allow from 192.168.1.0/24 to any port 8765 proto tcp` and
  `sudo ufw allow in on tailscale0 to any port 8765 proto tcp`.

## Published images

Each version tag (`v0.1.0`) builds both images on GitHub Actions
(`.github/workflows/images.yml`) and pushes them to GitHub Container Registry:

- `ghcr.io/curiousmoose24/livesplitter`: PANNs CNN14 on PyTorch (GPU, CPU fallback), ~13 GB
- `ghcr.io/curiousmoose24/livesplitter-lite`: EfficientAT mn10 on ONNX Runtime, no PyTorch, ~5 GB

Tags: the version (`0.1.0`, `0.1`) and `latest`. Running from them needs no checkout:

```sh
mkdir -p ~/docker/livesplitter && cd ~/docker/livesplitter
curl -LO https://raw.githubusercontent.com/curiousmoose24/livesplitter/main/compose.yml
curl -L -o .env https://raw.githubusercontent.com/curiousmoose24/livesplitter/main/.env.example
# edit .env (folders, TZ, keys), then:
docker compose up -d     # pulls the image; models download to ./config on first use
```

For the lite image, use `docker/compose.lite.yml` as the `compose.yml` instead (port
8767). Both still need the NVIDIA driver and `nvidia-container-toolkit` for the GPU, or
delete the `deploy:` block to run on the CPU.

## Output and beets

Albums are written to `output_dir/<Artist>/<YYYY-MM-DD> - <Venue>/<NN> - <Title>.<ext>`,
with `cover.jpg` (by default the YouTube thumbnail; a job's **Cover art** menu can pick the
album's cover from MusicBrainz / the Cover Art Archive, a picture of your own, or none;
black bars trimmed and padded square), a `.cue`
sheet over the original recording and `plan.json` (re-split
without re-analyzing). FLAC and other lossless sources are cut sample-exactly; MP3, AAC,
Opus and Vorbis are stream-copied with cuts on codec frames. No packet is lost, but decoders
restart at each cut, so playback across a boundary drops a few milliseconds (Opus ~2 ms,
MP3 ~11 ms, Vorbis ~21 ms) or, for AAC, adds ~21 ms of decoder warm-up. Cuts usually sit in
applause, where this is inaudible. For sample-exact, gapless tracks set
`CS_EXACT_LOSSY_CUTS=true`: each track is re-encoded once with the source codec and
bitrate. Tags mark the album `releasetype=live`.

The **Format** menu next to **Export** on a job's page (or `CS_EXPORT_FORMAT`) picks FLAC,
MP3, Opus, AAC or Ogg Vorbis instead of the source's format, with an optional bitrate
(`CS_EXPORT_BITRATE_KBPS`; default 192 kbps, Opus 128). Each track is then encoded once
from the original recording, with sample-exact cuts. A source already in that format is
cut without re-encoding. Converting a lossy source (a YouTube download) to another lossy
format costs some quality, and converting it to FLAC makes bigger files, not better ones.

If the library is managed by beets, don't let it re-match the tracks: beets tends to
replace live tracks with the studio release's metadata. Either import as-is,

```sh
beet import -A "/music/The Band/2024-05-17 - The Fillmore"
```

or point `CS_OUTPUT_DIR` at a staging folder outside the paths beets imports from, and
move albums into the library yourself.

## Third-party models and data

- Sound events use PANNs CNN14 (16 kHz) by Qiuqiang Kong et al., "PANNs: Large-Scale
  Pretrained Audio Neural Networks for Audio Pattern Recognition" (2020). Network code
  adapted from https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT); weights from
  https://zenodo.org/records/3987831 (CC BY 4.0).
- Banter uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) with
  OpenAI's Whisper models (MIT) as converted by Systran, downloaded on first use.
- Fingerprints (optional) use [Chromaprint](https://acoustid.org/chromaprint)'s `fpcalc`
  (LGPL 2.1) and the [AcoustID](https://acoustid.org) web service (free for
  non-commercial use); Shazam lookups use the unofficial
  [shazamio](https://github.com/shazamio/ShazamIO) (MIT).
- The lite image's sound events use EfficientAT's mn10 by Florian Schmid et al.,
  "Efficient Large-Scale Audio Tagging via Transformer-to-CNN Knowledge Distillation"
  (2023): code and weights from https://github.com/fschmid56/EfficientAT (MIT), exported
  to ONNX when the image is built (`docker/export_mn10.py`).
- Test audio: see `tests/fixtures/audio/README.md`.

## License

MIT, see `LICENSE`. The third-party models and tools above keep their own licenses.
