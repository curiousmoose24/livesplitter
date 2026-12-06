# How the cuts are found

Finding where songs start and end is the hard part, so livesplitter gathers every cheap
clue about the setlist first, then uses audio analysis to place the exact cut points.

1. **The setlist:** YouTube chapters, timestamps in the description or in a top-level
   comment (`CS_FETCH_COMMENTS=true`, up to `CS_MAX_COMMENTS`), then setlist.fm (needs a
   key) and MusicBrainz studio durations. A timestamped list of at least 3 songs, ending
   within 20 min of the recording's end, is trusted.
2. **The audio:** a sound-event tagger (CNN14, or EfficientAT mn10 in the lite image)
   scores music, applause and speech every 0.1 s, alongside level, silence and novelty.
3. **Stage talk:** where the tagger hears speech for at least 2 s, faster-whisper
   transcribes it (only there: a 2 h show takes seconds). "Thank you", "this next one" and
   count-ins pull cuts to the talk's end; a cut never splits the talk; "this one's called
   X" titles the next song when the setlist has no entry for it.
4. **Placing the cuts:** the setlist is aligned over the music, and each cut snaps to the
   quietest point of the gap around it.

## Banter, applause, intro and outro

- **Banter:** with `CS_GAP_POLICY=separate_if_long` (as in `compose.yml`), talk between
  songs becomes its own "Banter" segment when the gap is at least 45 s
  (`CS_BANTER_SEPARATE_MIN_S`) or holds at least 5 s of talk. All talk in a stretch without
  music counts as one gap, however long its pauses (a band introduced one by one). With
  `to_previous` (the default) it stays at the end of the song before it.
- **Applause:** at least 3 s of applause at a song's end becomes an "Applause" segment,
  starting where the music stops (or in the quiet just before the clapping's attack).
- **Intro and outro:** at least 5 s of talk before the first song is an "Intro"; talk after
  the last one is an "Outro", cut just before the first word.

On the review page, **Talk/Applause in songs** joins these to the song before them when
exporting; **as own tracks** exports them separately.

## Fingerprint votes (optional, off by default)

With `CS_FINGERPRINT_ENABLED=true`, a 25 s clip from the middle of each song is looked up on
[AcoustID](https://acoustid.org) (needs `CS_ACOUSTID_API_KEY`, free from
https://acoustid.org/new-application) and, with `CS_FINGERPRINT_SHAZAM=true`, on Shazam.
A match is a vote on the title the song already has: agreement raises its confidence,
disagreement lowers it and says what was heard. Titles from the setlist, chapters or
banter are never replaced; a "Track NN" song takes a match's title only if it is by the
show's artist or both services agree. Live recordings rarely match studio fingerprints,
so expect most songs to get no vote.

Shazam is unofficial and can break at any time, so it runs in a separate process and is
not in the image: `pip install '.[shazam]'` (on Python 3.14, also
`pip install --no-deps shazamio-core==2.0.0`).

## Settings

Every setting is an environment variable `CS_<NAME>` (see `livesplitter/config.py`).
The ones worth knowing:

| Variable | Default | |
|---|---|---|
| `CS_GAP_POLICY` | `to_previous` | `separate_if_long`: banter as its own segment |
| `CS_BANTER_ENABLED` | `true` | transcribe stage talk |
| `CS_WHISPER_MODEL` | `small` | or `medium` |
| `CS_WHISPER_LANGUAGE` | `en` | empty to detect |
| `CS_BANTER_CUE_BEFORE`, `CS_BANTER_CUE_AFTER` | English phrases | JSON lists, for other languages |
| `CS_MIN_SONG_S` | `90` | shorter segments merge into a neighbour |
| `CS_FETCH_COMMENTS` | `false` | setlists from YouTube comments |
| `CS_AUTO_EXPORT_MIN_CONFIDENCE` | none | export without review above this |
| `CS_EVENTS_MODEL` | `panns_cnn14_16k` | `efficientat_mn10_as` in the lite image |
