# Task 03 — Priors from source timestamps

## Goal
Extract a setlist with start times from the source metadata: chapters, the description, and comments. When the timestamps are complete, the decision engine (task 07) only has to refine cut positions.

## Scope
Put this in `concert_splitter/priors/timestamps.py`, with one entry point: `priors_from_source(assets, job=None, settings=None) -> Priors | None`. `job` supplies the overrides and `settings` the configurable patterns; both are optional, so `priors_from_source(assets)` also works. Returns `None` only when the source has neither a usable list nor any artist, date or venue metadata.

1. **Chapters**
   - If the source has 3 or more chapters, use them.
   - Skip non-song chapters, i.e. titles that match patterns like `intro`, `encore break`, `crowd`, `tuning`. Keep this pattern list in config.
2. **Description and comments**
   - Parse `mm:ss` or `h:mm:ss` timestamp lines with a regex that tolerates:
     - leading numbering (`1.`, `01 -`)
     - bullets
     - separators (`-`, `–`, `|`, `:`)
     - the title appearing before or after the timestamp
   - Strip leftovers from the title, such as trailing ` (cover)` or `[Live]`, but only when that is configurable.
3. **Choosing a candidate list**
   - A candidate list qualifies only if it has at least 3 entries, its times are strictly increasing, and the last time is less than the duration.
   - Choose among qualifying lists in this order: chapters, then the description, then the comment with the most entries. Break ties by upvotes.
4. **Building the result**
   - Set `complete_timestamps=True` when every entry has a start time.
   - Fill `known_start_s` for each entry.
5. **Artist, date and venue**
   - Parse them from the title using common patterns: `Artist - Live at Venue (YYYY)`, `Artist @ Venue, City DD/MM/YYYY`, and similar.
   - Values in `job.overrides` always win.

## Acceptance criteria
- A table-driven test with at least 15 real-world-style description and comment formats. Write them as synthetic strings.
- Lists that don't increase monotonically are rejected.
- Picking the comment with the most entries works when there are several candidate comments.

## Implementation notes
- **Bare names:** `parse_title` takes an artist from a title only when the title has some structure: an "@"/"live at" marker, a " - " style separator, or a date.
  - A bare name like `show.flac` or "Daft Punk" leaves the artist unset, so export files it under "Unknown Artist" instead of `show/show/`.
  - Tags or a job override can still supply the artist.

**Addendum — setlists without timestamps:** when no timed list qualifies, a plain list under
a "Set list" / "Setlist" / "Track list" / "Songs performed" heading in the description becomes
the entries (order and titles, `known_start_s` unset, `source="description"`). The list ends at
a blank line, the next section ("MUSICIANS", "Credits:" ...), a link or a line of prose. Task 04
then keeps it instead of searching setlist.fm (it is certainly this show's), and only adds
MusicBrainz durations when the artist is known.
