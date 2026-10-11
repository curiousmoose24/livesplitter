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
   - Hover a boundary to see its `reasons`.
   - Keyboard: space to play or pause; `[` and `]` to jump to the previous or next boundary; play 5 s before and after a boundary to check it.
   - Editable album-level fields: artist, date, venue, city.
   - Buttons: **Save** (`POST /jobs/{id}/plan`), **Export**, and **Re-run with these priors** (`pipeline.analyze(job, settings, priors=...)`).
3. **Auto-export threshold:** a setting in the UI that writes `auto_export_min_confidence`.
4. **Access:** no auth by default. It is LAN- or tailnet-only and sits behind a reverse proxy. Document that it should not be exposed publicly without the proxy's SSO.

## Constraints
- No frontend build step. Use plain HTML and JS modules with wavesurfer from a CDN, or a vendored copy.
- It must work on a phone-width screen for quick checks.

## Acceptance criteria
- An edited plan round-trips, and the export reflects the edits.
- Contiguity holds after any sequence of drags, splits and merges. Test this with a small JS unit test or a backend validation that rejects invalid plans.
