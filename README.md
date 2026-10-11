# Concert Splitter

Splits a full concert recording (audio file, video file or YouTube link) into
individually tagged songs. See `livesplitter-spec/` for the design and task plan.

## Development

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/ruff check .
```
