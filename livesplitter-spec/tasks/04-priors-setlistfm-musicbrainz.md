# Task 04 — Priors from setlist.fm and MusicBrainz

## Goal
When task 03 can't produce complete timestamps, get the song order and count from setlist.fm, and get expected durations from MusicBrainz.

## Scope
Put this in `concert_splitter/priors/online.py`.

1. **setlist.fm**
   - Client: `fetch_setlist(artist, date, venue=None, city=None) -> list[str] | None`
     - Use the setlist.fm REST API search endpoint.
     - Send the `x-api-key` header from `settings.setlistfm_api_key` (from the environment, or saved in the UI: task 11).
     - Send `Accept: application/json`.
   - Flatten the sets, including encores, into one ordered list.
   - Mark tape or intro entries, and skip them by default.
   - If several setlists match, choose the one that fuzzy-matches the venue (use `rapidfuzz`).
   - If there's no API key or no match, return `None` and log a warning. This is not an error.
2. **MusicBrainz**
   - `lookup_duration(artist, title) -> (duration_s, recording_mbid) | None`
   - Use `musicbrainzngs` or plain requests.
   - Set a proper User-Agent, from `settings.musicbrainz_user_agent`.
   - Rate-limit to 1 request per second.
   - Take the median length across the official studio recordings that match. Don't use the first hit.
3. **Merge:** `build_priors(assets, job, settings) -> Priors`
   - Start from task 03's result if there is one.
   - If task 03's result is complete, return it. You may still enrich titles with MBIDs and durations.
   - Otherwise, use setlist.fm for the entries and MusicBrainz for `expected_duration_s`.
   - If neither is available, return `Priors(source="none", entries=[])`. Task 07 then falls back to unconstrained change-point mode.
4. **Cache** every HTTP response under `config_dir/cache/` using `requests-cache` or a simple JSON cache, with a 30-day TTL.

## Acceptance criteria
- Tests use recorded fixture JSON. No live network calls in CI.
- With no API key set, the pipeline still runs.
- The duration median ignores live, demo and remix recordings.
