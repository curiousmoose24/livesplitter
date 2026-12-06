# Task 09 — Export: cutting, tagging, cue sheet

## Goal
Write the final tracks from the original audio stream, tag them, and lay them out so Navidrome can read them.

## Scope
Put this in `livesplitter/export/`, with one entry point: `export(plan, assets, settings) -> list[Path]`.

1. **Cutting with ffmpeg, from `assets.source_audio`:**
   - FLAC sources: re-encode each segment to FLAC (lossless). Sample-accurate cuts need this.
   - MP3, AAC and Opus sources: stream-copy (`-c copy`) and accept cuts on frame boundaries, which are within about 26 ms. Add a config option `exact_lossy_cuts` that re-encodes to the same codec at the source bitrate instead.
   - Video-derived sources: the same rules apply to the extracted stream.
   - Gapless: no fades and no padding.
2. **Folder layout:**
   ```
   output_dir/<Artist>/<YYYY-MM-DD> - <Venue>/<NN> - <Title>.<ext>
   ```
   - Sanitize the names for the filesystem.
   - `NN` is zero-padded to the total track count.
   - If the date is unknown, the folder is the venue alone (no `Unknown Date`).
3. **Tags (mutagen), written to FLAC (Vorbis comments), MP3 (ID3v2.4) and M4A:**
   - `artist`, `albumartist`
   - `album` = `Venue`, preceded by its intro when the source had one (`Live on KEXP`). The date has its own tag and is in the folder name.
   - `title`
   - `tracknumber`, `tracktotal`
   - `date`
   - `genre` = `Live`, configurable
   - `comment` = source URL or file name
   - MusicBrainz recording ID, when present
   - a `releasetype=live` style tag, so library tools treat the album as live
4. **Cover art:** embed the plan's chosen cover (`SplitPlan.cover`; default: the YouTube thumbnail when there is one), and also write `cover.jpg` in the album folder.
   - `"album"` and `"file"` are pictures kept in the job's work folder (`cover-album.*` from the review page's lookup, `cover-file.*` uploaded); missing, they fall back to the thumbnail with a warning. `"none"`: no cover. Whatever the source, the result is a JPEG (a PNG upload is re-encoded). `cs resplit` reuses the album's own `cover.jpg`, and without one exports none.
   - The thumbnail becomes square album art. Black letterbox or pillarbox bars are trimmed, but only when they come in a matching pair, so a dark stage edge is kept. The picture is then padded to a centred square with black bands, never cropped: stage shots have people at the edges. `"thumbnail_wide"`: the bars are trimmed but the picture keeps its own shape (16:9), not padded (players that show art square may crop it).
   - A FLAC or Ogg picture block records the image's width, height and depth.
5. **Cue sheet:** write a `.cue` file and `plan.json` (the full `SplitPlan`) into the album folder. That lets you re-split later without re-analyzing.
6. **Safety:** write everything to a temporary folder, then move it into place atomically. Never overwrite an existing album folder unless `overwrite=true`; otherwise suffix the folder name with ` (2)`.

## Note for the deployment
This output may go into a beets-managed library. beets tends to re-match live tracks to studio releases. The README must document `beet import -A` (as-is), or exporting to a staging folder that beets skips.

## Acceptance criteria
- Exported FLAC tracks, concatenated, are sample-identical to the source. Test this by decoding and comparing.
- The tags read back correctly with mutagen.
- The cue sheet indexes match the segment starts.

## Implementation notes
- **Cutting:** every mode is a single ffmpeg pass.
  - Lossless sources go through `asetpts=N/SR/TB` → `asplit` → `atrim` at sample positions → `asetnsamples` (4096-sample frames; a cut just before a decoded frame boundary would otherwise start a track with a frame of a few samples, which the FLAC encoder refuses) → FLAC per track. The tracks concatenate bit-identically to the source and keep its bit depth.
  - Lossy sources (MP3, AAC→`.m4a`, Opus incl. WebM→`.opus`, Vorbis→`.ogg`) are stream-copied by the segment muxer. Every packet lands in exactly one track.
  - Codecs without a taggable audio container (AC-3, DTS, ... from videos) go to FLAC: 24 bits of their decode.
  - `exact_lossy_cuts` re-encodes the lossy codecs at the source bitrate, and the result is gapless.
  - Measured stream-copy behavior per cut: no packet is lost, but playback drops Opus ~2 ms, MP3 ~11 ms and Vorbis ~21 ms, and AAC adds ~21 ms of decoder warm-up. That's inherent to restarting a decoder mid-stream, and within the accepted ~26 ms.
  - A plan with a track shorter than 0.1 s (a few codec frames) can't be stream-copied, so it is cut exactly instead. The same happens if the segment muxer writes the wrong number of files.
- **Timeline:** cuts are in decoded samples from the first sample, like the analysis WAV, so a non-zero stream start time doesn't shift them. If the container's duration and the decoded length differ by more than 0.5 s (timestamp gaps), copy mode would cut by the wrong timeline, so export falls back to sample-exact cutting.
- **Naming:**
  - Album folder: `YYYY-MM-DD - Venue`, or whichever of the two is known, then the source title, then the album title (`Live`).
  - Album tag: `<venue_intro> <venue>` (`Live at Wembley Stadium`, or the user's own intro: `Recorded at Studio 4`), or the venue alone. `cs resplit` reads the intro back as whatever precedes the venue (or city) in the album title. A city counts only with an intro (`Live in Moscow`). Without either, the source title, then `Live`. No date.
  - `cs resplit` gets the intro back by matching the cue's album title against `REM VENUE` or `REM CITY`.
  - The cue sheet carries `REM VENUE` and `REM CITY`, which `cs resplit` reads back. For cue sheets from older exports, whose album title was `YYYY-MM-DD – Venue, City`, it parses that title instead.
  - `NN` is zero-padded to the track count, with at least two digits.
  - Names are sanitized for SMB/Windows and capped at 200 bytes.
- **Banter:** banter segments are exported as tracks too, so the album stays gapless.
- **MusicBrainz IDs:** songs map to setlist entries in order. A title edited in review falls back to the one entry with that exact title, and otherwise gets no ID.
- **Tags:** Picard mappings, plus `RELEASETYPE`/`MusicBrainz Album Type` = `live`.
- **Settings:** `CS_EXACT_LOSSY_CUTS`, `CS_OVERWRITE`, `CS_EXPORT_GENRE`, `CS_EXPORT_FORMAT`, `CS_EXPORT_BITRATE_KBPS`.
- **Export format** (`original` | `flac` | `mp3` | `opus` | `aac` | `vorbis`, also set from the review page): `original` is the behaviour above. Any other format that differs from the source's codec is cut exactly and each track is encoded once from the original stream (the only encode), at `export_bitrate_kbps` or the format's default (MP3/AAC/Vorbis 192, Opus 128). A source already in the chosen format is cut as it is, with no re-encode, and the bitrate is ignored. Opus output is 48 kHz.
- **Cue sheet:** `FILE` names the original recording. `INDEX` is `mm:ss:ff` at 75 frames/s, rounded half up.
- **Atomic writes:** the album is written to a hidden `.cs-export-*` folder in the artist folder (same filesystem), then renamed into place. `overwrite` swaps the folders and deletes the old one afterwards. The plan is validated (contiguous, from 0 to the audio's end) before anything is written.
- **Speed (2-hour show, 20 tracks):** FLAC ~9 s, MP3 stream copy ~1 s.

**Addendum — deleted tracks (`Segment.skip`):**
- Every segment is still cut, in one pass, so the kept tracks are exactly what a full export gives. Exact cuts don't encode the deleted ones at all. A stream copy writes them (the segment muxer cuts every part, at next to no cost) and removes them before the album moves into place.
- The kept tracks are numbered 1…N in file names, `tracknumber` and `tracktotal`. `plan.json` keeps the deleted segments.
- **Cue sheet:** only the kept tracks are listed. A deleted stretch becomes the next track's `INDEX 00` pregap, which players skip. `cs resplit` reads a pregap back as a deleted banter segment.
  - A deleted last track has no next track to carry its pregap: a `REM DELETED_FROM mm:ss:ff` line after the last track marks it (players ignore `REM`), and `cs resplit` reads it back as a deleted "Outro" segment.
- A plan with every track deleted is refused.

**Addendum — talk in songs (`SplitPlan.talk == "in_songs"`):** `layout.track_groups` gives the segments each track is made of: in each run of kept segments that follow one another (a deleted one breaks a run, since a track is one stretch of audio), every song takes the talk after it, and the run's first song the talk before it; a run without a song keeps its talk as tracks of its own. `layout.as_exported` merges each group into one segment (the song's title and tags, the group's span) before cutting, tagging and the cue sheet, so the tracks stay gapless. `plan.json` keeps the plan as edited (all segments, `talk` included). `ui/static/plan.js` `trackGroups` mirrors the rule; `tests/talk_cases.json` holds the cases both test.

**Addendum — applause (`SplitPlan.applause`):** applause segments join songs like talk, under their own setting (`layout.joins_song`): `"in_songs"` (default) puts each into the song before it (before the first song, into that song); `"separate"` exports each as its own track, "Applause". Talk or applause set apart is a track by itself and splits the run it is in, as a deletion does. `cs resplit` reads "Applause" tracks back as applause segments, with `applause` set to `"separate"`. The tracklist preview marks a track with applause in it (`PreviewTrack.applause`).

**Addendum — live folder:** with `live_folder` (a UI setting, in the job list's Output folder section; off by default) albums go in `output_dir/<Artist>/<live_folder_name>/<album>` (`live_folder_name` defaults to "Live"; one valid folder name, else 422). `export.album_parent` builds the folder for export and the tracklist's folder view alike. `cs resplit` puts an album back in the folder it is in (`export(..., into=album_dir.parent)`), wherever that is. Turning it on or off doesn't move albums already exported; a re-export of one lands in the new place as a new album.
