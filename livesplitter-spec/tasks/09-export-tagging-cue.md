# Task 09 — Export: cutting, tagging, cue sheet

## Goal
Write the final tracks from the original audio stream, tag them, and lay them out so Navidrome can read them.

## Scope
Put this in `concert_splitter/export/`, with one entry point: `export(plan, assets, settings) -> list[Path]`.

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
   - If the date is unknown, use `Unknown Date`.
3. **Tags (mutagen), written to FLAC (Vorbis comments), MP3 (ID3v2.4) and M4A:**
   - `artist`, `albumartist`
   - `album` = `YYYY-MM-DD – Venue, City`
   - `title`
   - `tracknumber`, `tracktotal`
   - `date`
   - `genre` = `Live`, configurable
   - `comment` = source URL or file name
   - MusicBrainz recording ID, when present
   - a `releasetype=live` style tag, so library tools treat the album as live
4. **Cover art:** embed the YouTube thumbnail when there is one, and also write `cover.jpg` in the album folder.
5. **Cue sheet:** write a `.cue` file and `plan.json` (the full `SplitPlan`) into the album folder. That lets you re-split later without re-analyzing.
6. **Safety:** write everything to a temporary folder, then move it into place atomically. Never overwrite an existing album folder unless `overwrite=true`; otherwise suffix the folder name with ` (2)`.

## Note for the deployment
This output may go into a beets-managed library. beets tends to re-match live tracks to studio releases. The README must document `beet import -A` (as-is), or exporting to a staging folder that beets skips.

## Acceptance criteria
- Exported FLAC tracks, concatenated, are sample-identical to the source. Test this by decoding and comparing.
- The tags read back correctly with mutagen.
- The cue sheet indexes match the segment starts.
