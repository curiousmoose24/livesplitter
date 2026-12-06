# Using livesplitter

The UI is at `http://<server>:8766` (the port in `compose.yml`; the lite container uses 8767).

## Adding recordings

On the job list page, drop audio or video files or links into the **Add a recording** box,
click it to pick files, or paste a link anywhere on the page. Files upload into the input
folder and are handled like dropped ones. Links can come from YouTube or any other site
yt-dlp supports (`GET /sources` lists them). Behind a reverse proxy, raise its upload limit
(nginx `client_max_body_size 0;`; Caddy has none by default).

Files dropped into the watch folder become jobs once unchanged for 30 s, then move to its
`.done/` or `.failed/` subfolder. Jobs run one at a time. While one runs, the list and its
review page show each stage (get the audio, find the setlist, analyze, listen to the
stage talk, place the cuts, prepare the review or export) with times and estimates.

## The review page

- Drag a region edge to move a cut (its neighbour follows), or nudge it by ±0.1/±1 s.
- Keys: <kbd>space</kbd> play/pause, <kbd>[</kbd> <kbd>]</kbd> previous/next cut,
  <kbd>c</kbd> play 5 s either side of the nearest cut, <kbd>s</kbd> split at the
  playhead, <kbd>Ctrl+Z</kbd> undo.
- Edit titles, the kind of each segment (song, banter, applause), and the album's artist,
  date, venue, city and intro (`Live at`, or your own words). Hover a cut for its reasons.
- **Talk in songs / as own tracks** and **Applause in songs / as own tracks** choose
  whether banter and applause join the song before them or become tracks of their own.
- **Delete** a track to leave it out of the export (an interview, a false start); the
  tracks after it are renumbered, and **Restore** brings it back.
- **Files** shows the imported file and the exported tracks (codec, bitrate, sample rate,
  bit depth, channels, length, size).
- **Save**, **Export** (a re-export replaces the job's album), or **Re-run with these
  priors**: with unchanged titles the setlist is looked up again from the album fields;
  with edited titles, those songs are the setlist.

Confidence colours: green ≥ 0.8, amber 0.5–0.8, red < 0.5.

## Settings in the UI

The job list's panels set the **setlist.fm** key (checked with setlist.fm, saved readable by
the service only, never shown again or logged), the default input and output **Folders**,
the auto-export threshold, the theme and lightweight graphics. A job's page has its own
output folder, **Format** and **Cover art** menus. Saved settings live in
`config/settings.json` and win over the environment; delete the file to go back to it.

The folder pickers stay inside `/music` (or `/input`), can create folders, and won't let
the output folder be the input folder or inside it. A file already in an old input folder
finishes there.

## Command line

```sh
cs split <url-or-file> [--artist X --date YYYY-MM-DD --venue Y --city Z] [--auto] [--out DIR]
cs resplit "<album folder>" [--source FILE]   # re-export after editing plan.json
cs serve                                      # worker + watch folder + API on :8765
cs check                                      # GPU report; exit 1 if it is unusable
```

`cs split` runs inline and exports when every cut reaches `CS_AUTO_EXPORT_MIN_CONFIDENCE`
(or with `--auto`); otherwise it prints the plan and saves it.

## API

`POST /jobs {"source", "overrides"?, "auto_export"?}`,
`POST /jobs/upload?filename=…&auto_export=…` (the file as the raw body), `GET /jobs`,
`GET /jobs/{id}` (with the plan and the running job's `progress`), `POST /jobs/{id}/plan`,
`POST /jobs/{id}/export`, `POST /jobs/{id}/rerun`, `DELETE /jobs/{id}`,
`GET /jobs/{id}/log`, `GET /sources`, `GET /health`, `GET`/`PUT /settings`. Local sources
must be inside the input folder. There is no authentication (see `docker.md`).
