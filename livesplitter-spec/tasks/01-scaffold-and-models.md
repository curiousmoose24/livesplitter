# Task 01 — Scaffold, shared models, config

## Goal
Create the package skeleton, the shared data models every other task depends on, and the settings object.

## Scope
1. `pyproject.toml`:
   - package `livesplitter`
   - pytest
   - ruff config
2. `livesplitter/models.py`, using pydantic v2 models:
   - `SourceKind` — an enum with the values `youtube`, `video_file`, `audio_file`.
   - `Job` — fields:
     - `id`
     - `source` (str: path or URL)
     - `kind: SourceKind`
     - `status`
     - `created_at`
     - `overrides` (optional: artist, date, venue, city, venue_intro)
   - `AudioAssets` — fields:
     - `analysis_wav: Path` (mono, 22050 Hz)
     - `source_audio: Path` (original stream, untouched)
     - `source_codec: str`
     - `duration_s: float`
     - `source_meta: dict` (title, description, chapters, comments, thumbnail path)
   - `SetlistEntry` — fields:
     - `position: int`
     - `title: str`
     - `expected_duration_s: float | None`
     - `known_start_s: float | None`
     - `mbid: str | None`
   - `Priors` — fields:
     - `artist`, `date`, `venue`, `city`
     - `venue_intro`: `VenueIntro` = a short text (1–40 characters, trimmed), or None: one of the sources' phrases `VENUE_INTROS` (`"Live at"`, `"Live from"`, `"Live in"`, `"Live on"`) or the user's own ("Recorded at"). It records how the source introduced the place. The album tag keeps it; the folder name and the setlist.fm search don't.
     - `entries: list[SetlistEntry]`
     - `source: Literal["chapters","description","comments","setlistfm","none"]`
     - `complete_timestamps: bool`
   - `SignalSet` — fields:
     - `frame_hop_s`
     - a dict of name → 1-D numpy array, aligned to the same frame grid
     - must be serializable to `.npz`: `save(path, cache_key=None)` (atomic) and `load(path)`; `load_cached(path, cache_key) -> SignalSet | None` returns `None` when the file is missing, corrupt or saved under another key (the signal caches of tasks 05/06)
   - `Boundary` — fields:
     - `time_s`
     - `confidence: float` (0–1)
     - `reasons: list[str]`
   - `Segment` — fields:
     - `index`
     - `start_s`, `end_s`
     - `kind: SegmentKind` = `"song"`, `"banter"` (stage talk: intro, between songs, outro) or `"applause"` (after a song, or before the first; task 08)
     - `title`
     - `confidence`
     - `reasons: list[str]` (default empty; e.g. `"unlabeled"`, added in task 08)
     - `skip: bool` (default False): deleted in review (task 11). The segment stays in the plan, so the plan still tiles the recording; export leaves it out (task 09).
   - `SplitPlan` — fields:
     - `job_id`
     - `segments: list[Segment]`
     - `boundaries: list[Boundary]`
     - `priors: Priors`
     - `cover: CoverChoice | None` — the album art chosen in review: `"thumbnail"` (squared), `"thumbnail_wide"` (its own 16:9 shape), `"album"` (MusicBrainz / Cover Art Archive), `"file"` (uploaded) or `"none"`; None means the thumbnail if there is one (tasks 09, 11)
     - `talk: TalkMode` — `"separate"` (default: intro, banter and outro segments are tracks of their own) or `"in_songs"` (export makes each part of the song before it; an intro, of the song after it). The segments stay in the plan either way (tasks 09, 11)
     - `applause: ApplauseMode` — `"in_songs"` (default, as before applause was told apart: each applause segment is part of the song it follows; before the first song, of that song) or `"separate"` (tracks of their own). The segments stay in the plan either way (tasks 09, 11)
3. `livesplitter/config.py`, a pydantic-settings `Settings` with env prefix `CS_`:
   - **Paths:** `input_dir`, `output_dir`, `config_dir`, `work_dir`, plus `output_root` (the folder the UI's output picker browses; defaults to `output_dir`)
   - **Timing:**
     - `FRAME_HOP_S = 0.1`
     - `min_song_s = 90`
     - `duration_tolerance = 0.4`
     - `snap_window_s = 3.0`
   - **Gap policy:** `gap_policy: Literal["to_previous","to_next","separate_if_long"] = "to_previous"`
   - **Banter:** `banter_separate_min_s = 45`
   - **Export:** `auto_export_min_confidence: float | None = None`, `export_format` (`original` | `flac` | `mp3` | `opus` | `aac` | `vorbis`, default `original`), `export_bitrate_kbps: int | None = None` (task 09)
   - **External services:**
     - `setlistfm_api_key`
     - `musicbrainz_user_agent`
   - **Hardware:** `device: Literal["auto","cuda","cpu"] = "auto"`
4. Empty subpackages matching the layout in `CLAUDE.md`, each with an `__init__.py`.
5. Pipeline stub `livesplitter/pipeline.py`:
   ```
   run(job) -> SplitPlan  # ingest → priors → signals → decide
   export(plan, assets, settings) -> list[Path]  # matches task 09
   ```
   `analyze(job, settings=None, priors=None) -> (SplitPlan, AudioAssets)` is also exposed so callers (task 10) keep the assets that export needs. Passing `priors` skips the priors stage (task 11's "Re-run with these priors"). `ingest` reuses `work_dir/<job>/assets.json` from an earlier complete run of the same job, so re-runs don't download or decode again.
   Each stage calls a function that later tasks implement. Until then the stubs raise `NotImplementedError`.

## Acceptance criteria
- `pip install -e .` works.
- `pytest` passes, with a test that round-trips every model through JSON.
- `SignalSet` saves to and loads from `.npz` without loss.
