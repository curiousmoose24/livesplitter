# Concert Splitter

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
.venv/bin/python -c "from pathlib import Path; from concert_splitter.signals.panns import ensure_weights; ensure_weights(Path('.models'))"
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

API: `POST /jobs {"source", "overrides"?, "auto_export"?}`, `GET /jobs`,
`GET /jobs/{id}` (with the plan), `POST /jobs/{id}/plan`, `POST /jobs/{id}/export`,
`POST /jobs/{id}/rerun`, `DELETE /jobs/{id}`, `GET /jobs/{id}/log`, `GET /health`,
`GET`/`PUT /settings`. Local sources must be inside `input_dir`.

### Review UI

Open `http://<host>:8765/`: the job list, and a review page per job. On the review page:

- drag a region edge to move a cut (its neighbour follows), or nudge it by ±0.1/±1 s;
- <kbd>space</kbd> play/pause, <kbd>[</kbd> <kbd>]</kbd> previous/next cut, <kbd>c</kbd>
  play 5 s either side of the nearest cut, <kbd>s</kbd> split at the playhead,
  <kbd>Ctrl+Z</kbd> undo;
- edit titles, song/banter, and artist/date/venue/city; hover a cut for its reasons;
- **Save**, **Export** (a re-export replaces the job's album), or **Re-run with these
  priors**. With unchanged titles a re-run looks the setlist up again using the album
  fields; with edited titles, those songs are the setlist.

Colours: green ≥ 0.8, amber 0.5–0.8, red < 0.5 confidence. The waveform plays a small
mono preview made once per job in the work folder. The auto-export threshold set on the
list page is saved in `config_dir/settings.json` and wins over
`CS_AUTO_EXPORT_MIN_CONFIDENCE`; delete the file to go back to the environment.

**The API and UI have no authentication.** Keep them on the LAN or tailnet, behind the
reverse proxy, and never publish port 8765 directly. If they must be reachable from
outside, put them behind the proxy's SSO (e.g. Authelia or Authentik forward auth).

## Output and beets

Albums are written to `output_dir/<Artist>/<YYYY-MM-DD> - <Venue>/<NN> - <Title>.<ext>`,
with `cover.jpg`, a `.cue` sheet over the original recording and `plan.json` (re-split
without re-analyzing). FLAC and other lossless sources are cut sample-exactly; MP3, AAC,
Opus and Vorbis are stream-copied with cuts on codec frames. No packet is lost, but decoders
restart at each cut, so playback across a boundary drops a few milliseconds (Opus ~2 ms,
MP3 ~11 ms, Vorbis ~21 ms) or, for AAC, adds ~21 ms of decoder warm-up. Cuts usually sit in
applause, where this is inaudible. For sample-exact, gapless tracks set
`CS_EXACT_LOSSY_CUTS=true`: each track is re-encoded once with the source codec and
bitrate. Tags mark the album `releasetype=live`.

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
- Test audio: see `tests/fixtures/audio/README.md`.
