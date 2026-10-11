# Concert Splitter

Splits a full concert recording (audio file, video file or YouTube link) into
individually tagged songs. See `livesplitter-spec/` for the design and task plan.

## Development

```sh
python3 -m venv .venv
# torch: pick the CUDA build first. cu126 still runs on Pascal (GTX 1080, sm_61);
# use https://download.pytorch.org/whl/cpu on machines without an NVIDIA GPU.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest            # add -m "not slow" to skip ffmpeg/model integration tests
.venv/bin/ruff check .
```

The sound-event model weights (~360 MB) download to `config_dir/models/` on first use.
The slow model test looks for them in `.models/` (gitignored) or `$CS_TEST_MODELS_DIR`:

```sh
.venv/bin/python -c "from pathlib import Path; from concert_splitter.signals.panns import ensure_weights; ensure_weights(Path('.models'))"
```

## Third-party models and data

- Sound events use PANNs CNN14 (16 kHz) by Qiuqiang Kong et al., "PANNs: Large-Scale
  Pretrained Audio Neural Networks for Audio Pattern Recognition" (2020). Network code
  adapted from https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT); weights from
  https://zenodo.org/records/3987831 (CC BY 4.0).
- Test audio: see `tests/fixtures/audio/README.md`.
