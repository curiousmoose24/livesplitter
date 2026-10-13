# Task 11 — Review UI (Phase 2)

## Goal
Give a light human check before export. Automatic splitting will get most shows right but not all, and fixing a cut should take seconds.

## Scope
Put this in `concert_splitter/ui/`, served by the same FastAPI app at `/`.

1. **Job list:** show status, artist, date, the number of segments, and the lowest boundary confidence.
2. **Review page for a job:**
   - The waveform, drawn with wavesurfer.js and its regions plugin.
     - Serve a low-bitrate preview MP3 (generated once per job) instead of the full file.
     - Precompute the peaks server-side as JSON so a 3-hour file loads instantly.
   - One region per segment, colored by confidence: green ≥ 0.8, amber 0.5–0.8, red < 0.5.
   - Drag region edges to move cuts. Neighboring regions stay contiguous: moving one edge moves the shared boundary.
   - Each segment has editable title and kind (song or banter) fields, and an "Unlabeled" chip for `Track NN` entries.
   - Split a segment at the playhead, or merge it with the next one.
   - Delete a track (and restore it): it is greyed out, loses its track number and isn't exported.
   - Hover a boundary to see its `reasons`.
   - Keyboard: space to play or pause; `[` and `]` to jump to the previous or next boundary; play 5 s before and after a boundary to check it.
   - **Follow playhead** (checkbox, `f`): on, the zoomed waveform scrolls to keep the playhead centred; off, the view stays put while it plays. On by default; the choice is kept per browser (`localStorage`).
   - Editable album-level fields: artist, date, intro (`venue_intro`, a select), venue, city.
   - Buttons: **Save** (`POST /jobs/{id}/plan`), **Export**, and **Re-run with these priors** (`pipeline.analyze(job, settings, priors=...)`).
3. **Auto-export threshold:** a setting in the UI that writes `auto_export_min_confidence`.
4. **Access:** no auth by default. It is LAN- or tailnet-only and sits behind a reverse proxy. Document that it should not be exposed publicly without the proxy's SSO.

## Constraints
- No frontend build step. Use plain HTML and JS modules with wavesurfer from a CDN, or a vendored copy.
- It must work on a phone-width screen for quick checks.

## Acceptance criteria
- An edited plan round-trips, and the export reflects the edits.
- Contiguity holds after any sequence of drags, splits and merges. Test this with a small JS unit test or a backend validation that rejects invalid plans.

## Implementation notes
- **Pages:** `ui/routes.py` serves `/` (job list) and `/review/{id}` as static HTML, with ES modules from `/static/`. There is no build step. wavesurfer.js 7.12.12 and its regions plugin are vendored in `ui/static/vendor/` (BSD-3, license included), so the UI works without internet access. Everything else uses the JSON API.
- **Media:** `ui/media.py` makes `preview.mp3` (mono, 48 kb/s, from the analysis WAV) and `peaks.json.gz` (max |sample| per 1/20 s, as 0–100 integers) in the job's work folder. The worker makes both right after analysis when the job goes to review. The endpoints make them on demand otherwise, with a per-file lock. Both are remade when they are older than the analysis WAV, which a new ingest rewrites. `GET /jobs/{id}/peaks` sends the gzip as is when the browser accepts it. `GET /jobs/{id}/preview.mp3` supports range requests, so seeking in a 3-hour file is instant.
- **Editing:** `ui/static/plan.js` has pure functions: `moveCut`, `splitAt`, `mergeWithNext`, `setTitle`, `setKind`, `setDeleted`, `setAlbum` and `validate`. Delete sets `Segment.skip`: the cuts stay, and `trackNumbers` gives the numbers export will use. A merge stays deleted only if both halves were. Merging banter with a song gives that song (its title and reasons), so an "Intro" merged into the first song doesn't name it. `validate` refuses a plan with every track deleted. A cut is one shared time, so contiguity holds by construction. Cuts can't come within 1 s of each other. A moved or new cut gets confidence 1 and the reason "set by hand". Segment confidences are recomputed as in task 08 (the minimum of the two cuts, halved for unlabeled songs). Naming a "Track NN" song drops its `unlabeled` reason, and the remaining auto-named ones are renumbered in song order. Splitting banter gives two banter segments; only songs are ever unlabeled. Undo keeps one step per edit and per drag. `tests/ui/plan.test.mjs` (`node --test`, run from pytest) checks that 200 random sequences of drags, splits and merges stay valid. The server rejects anything else (`check_plan`, 422).
- **Re-run:** `POST /jobs/{id}/rerun {artist, date, venue, city, venue_intro, titles?}`. The album fields become the job's overrides. Without `titles` (the page sends them only when edited), the priors stage runs again, so a corrected artist or date can find the setlist online. With `titles` (every song in order, unlabeled ones too), they become the priors' entries for `analyze(priors=...)`. Entries keep their known start, expected length and MBID when their title is unchanged. A re-run always comes back for review, even for a job submitted with `auto_export`. The write is atomic (`JobStore.modify`) and refused while the job runs (409).
- **Re-export:** the job remembers its `album_dir`. A later export of the same job replaces that folder (also a " (2)" copy) instead of adding another copy. If the folder was deleted, it exports as usual. A different artist or album name still makes a new folder.
- **Watch folder:** a re-run of a job whose file is already in `.done/` leaves it there. Moving a file also rewrites the job's `assets.json`, so a re-run reuses the ingest instead of decoding again.
- **Auto-export threshold:** `GET/PUT /settings` (`service/prefs.py`) saves `auto_export_min_confidence` to `config_dir/settings.json` and applies it to the running worker. The saved value wins over the environment at startup.
- **Files:** `GET /jobs/{id}/files` (`service/fileinfo.py`) ffprobes the imported file (the local file, or the YouTube download), the audio extracted from a video, and the last export's tracks: size, container, codec, bitrate, sample rate, bit depth, channels, length. Results are cached by path, size and mtime. The review page lists them under **Files**.
- **setlist.fm API key:** a panel on the job list page saves `setlistfm_api_key` through `PUT /settings` after `online.check_key` asks setlist.fm once: refused (401/403) is a 422 and nothing is saved; no answer saves it and says so. It is write-only: `GET /settings` returns `{source: "ui" | "environment" | null, hint: "…ab12", check}` in its place, logs say only "saved" or "removed", and `settings.json` is mode 0600 while it holds a key. A saved key wins over `CS_SETLISTFM_API_KEY`; removing it (null or "") restores the environment's.
- **Export format:** a Format menu (and a Bitrate menu for lossy formats) next to Export saves `export_format` and `export_bitrate_kbps` through `PUT /settings`; see task 09.
- **Default folders:** the job list page's Folders panel shows the input folder (`input_dir`: watched, uploads land there) and the output folder, each with a **Change…** button opening the same picker (`GET/POST /folders` take `which: "input" | "output"`; the input picker browses `input_root`, default `input_dir`, in compose `/music`). `PUT /settings` with `input_dir` saves it like the output folder and takes effect at once (the watcher and uploads read `input_dir` each time). The output folder can't be the input folder or inside it, checked on the pair as it would be after the save (422). Saved folders are applied one by one at startup: a removed one falls back to the environment's and leaves the other be. A watched file moves to the `.done/` or `.failed/` next to where it was dropped, so a job from a previous input folder finishes there.
- **Output folder:** the review page's "Output folder" button, next to Export, opens a folder picker served by `GET /folders?path=` and `POST /folders` (create one level). It browses only under `output_root`, never into `input_dir`, `config_dir` or `work_dir` (compared as files, so a second mount of the inbox counts). `PUT /settings` with `output_dir` saves it like the threshold; a PUT changes only the fields it sends, and `settings.json` keeps only what the UI set. A saved folder that has disappeared is ignored at startup.
- **Adding jobs:** the list page has an "Add a recording" box (`ui/static/add.js`). Dropped or chosen files go one at a time to `POST /jobs/upload?filename=` as the raw body (XHR, for a progress bar; no multipart dependency). The server streams it to `input_dir/.uploads/` (hidden, so the watcher skips it), refuses it unless ffprobe finds an audio stream with a sample rate (422, nothing left behind), then renames it into `input_dir` (" (2)" when the name is taken) and adds the job with `watch_path`, so it moves to `.done/`/`.failed/` like a dropped file and the watcher never submits it again. Dropped or pasted http(s) links go to `POST /jobs`.
- **Live progress:** `concert_splitter/progress.py`. The worker installs a `Tracker` for its job (a context variable, like the job log); `log.stage_timer` marks stages running/done/failed, and pipeline code calls `progress.step(text)` and `progress.advance(done, total, unit)` (no-ops without a tracker, so tests and `cs split` are unchanged). Counted steps: yt-dlp download bytes (progress hook), ffmpeg position via `-progress pipe:1` (`run_cmd(..., progress_s=)`: decode, audio extraction, silencedetect, preview, cuts), PCM read by PANNs and the structure features, PANNs windows, weights bytes, MusicBrainz songs, Whisper seconds of talk, tracks tagged. `GET /jobs` and `GET /jobs/{id}` add `progress` (`stages`, `step` with `done/total/unit/eta_s`, `elapsed_s`) for the job the worker is running, else null. The list and review pages poll every 1.5 s while a job runs (`ui/static/progress.js`).
- **Jobs JSON:** gains `pending` (queued, or an export requested; the page polls while it is set) and `album_dir`.
- **Access:** no auth. The README says to use LAN/tailnet only, behind the reverse proxy, with its SSO if exposed.

**Addendum — the recording's ends and page error reports:**
- The first region's start and the last region's end aren't cuts, and they have no handle.
  - wavesurfer's regions plugin still reported a press there that moved a pixel (`update-end` ignores `resizeStart`/`resizeEnd`). `moveCut(0)` threw inside the plugin, which kept its resize state and reported it again on every redraw. Every later edit was applied but never drawn, so the page looked frozen while the audio played.
  - `onDrag` now ignores sides that aren't cuts.
- `static/report.js` is a classic script loaded before the modules. It posts errors, unhandled rejections and blocks of over 3 s (the page was busy) to `POST /ui/errors`, with the input just before. The server logs them as `browser error`, and the review page shows them on its message line. That is how the bug above was found.
- `/static` files are sent with `Cache-Control: no-cache` (revalidated by ETag), so an upgrade never mixes old and new modules.
