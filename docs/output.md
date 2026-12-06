# Output

Albums are written to `<output folder>/<Artist>/<YYYY-MM-DD> - <Venue>/<NN> - <Title>.<ext>`
(without a date, just the venue), with:

- `cover.jpg`: the YouTube thumbnail by default; a job's **Cover art** menu can pick the
  album's cover from MusicBrainz / the Cover Art Archive, a picture of your own, or none;
- a `.cue` sheet over the original recording, and `plan.json` (`cs resplit` re-exports
  from them without re-analyzing).

Tags include artist, album (`Live at <Venue>`), track numbers, date, MusicBrainz IDs where
known, and `releasetype=live`. `CS_LIVE_FOLDER=true` puts albums in
`<Artist>/Live/<album>` instead.

## Formats and gapless cuts

FLAC and other lossless sources are cut sample-exactly. MP3, AAC, Opus and Vorbis are
stream-copied with cuts on codec frames: no packet is lost, but decoders restart at each
cut, so playback across a boundary drops a few milliseconds (Opus ~2 ms, MP3 ~11 ms,
Vorbis ~21 ms) or, for AAC, adds ~21 ms of warm-up. Cuts usually sit in applause, where
this is inaudible. For sample-exact lossy tracks set `CS_EXACT_LOSSY_CUTS=true`: each
track is re-encoded once at the source's codec and bitrate.

The **Format** menu next to **Export** (or `CS_EXPORT_FORMAT`) picks FLAC, MP3, Opus, AAC
or Ogg Vorbis instead of the source's format, with an optional bitrate
(`CS_EXPORT_BITRATE_KBPS`; default 192 kbps, Opus 128). Each track is then encoded once
from the original recording. Converting a lossy source to another lossy format costs some
quality; converting it to FLAC makes bigger files, not better ones.

## beets

beets tends to replace live tracks with the studio release's metadata. Either import as is,

```sh
beet import -A "/music/The Band/2024-05-17 - The Fillmore"
```

or point the output folder at a staging folder outside the paths beets imports from, and
move albums into the library yourself.
