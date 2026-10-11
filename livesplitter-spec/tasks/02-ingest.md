# Task 02 — Ingest (YouTube, video, audio)

## Goal
Turn any `Job.source` into an `AudioAssets` object: one analysis WAV plus the untouched original audio stream, along with any source metadata.

## Scope
Put this in `concert_splitter/ingest/`, with one entry point: `ingest(job, settings) -> AudioAssets`.

1. **Source detection:**
   - An `http(s)` URL → `youtube`. Any yt-dlp-supported URL is fine.
   - A file with a video container or video stream (check with `ffprobe`) → `video_file`.
   - Anything else → `audio_file`.
2. **YouTube (yt-dlp Python API, not a subprocess):**
   - Download the best audio-only format into `work_dir/<job_id>/`.
   - Save the info JSON and keep `title`, `description`, `chapters`, `upload_date` and `uploader`.
   - Also download the thumbnail, converted to jpg.
   - Fetch comments only when `CS_FETCH_COMMENTS=true`. They are slow, so cap them with `max_comments` (default 500).
3. **Video files:**
   - Extract the best audio stream with `ffmpeg -vn -c:a copy` into a matching container (`.m4a`, `.opus`, `.flac`, `.mka`).
   - Transcode to FLAC only if stream copy fails.
4. **Audio files:**
   - Use them in place. Record the codec with `ffprobe`.
5. **Analysis WAV:**
   - Always produce `analysis.wav`: mono, 22050 Hz, 16-bit, made with ffmpeg.
   - Analysis is the only place resampling happens.
6. **Duration and codec:** take both from `ffprobe`.

## Rules
- Never modify files in `input_dir`.
- Wrap every external command in a helper. The helper raises `IngestError` and includes stderr in the message.

## Acceptance criteria
- Unit tests cover source detection and command construction, with subprocess and yt-dlp mocked.
- An integration test, marked `@pytest.mark.slow`, runs on a generated 60 s FLAC and a generated mp4 with an AAC track.
- Running on an mp4 never re-encodes the audio when stream copy is possible. Check this with ffprobe on the output codec.
