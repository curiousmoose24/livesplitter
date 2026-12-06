# Task 05 — Sound-event signal (applause / speech / music)

## Goal
Produce frame-level probabilities that tell the decision engine where the gaps between songs are. This is the most useful signal in the system.

## Scope
Put this in `livesplitter/signals/events.py`, with one entry point: `sound_event_signals(assets, settings) -> SignalSet`.

1. **Model:** use PANNs (`panns_inference`, CNN14) as the default. YAMNet or BEATs may sit behind the same interface as alternatives.
   - The model choice is a config value.
   - Model weights download to `config_dir/models/` on first use. Never bake them into the image.
2. **Windowing:** run the model over the analysis WAV in about 1 s windows. Use a hop that matches `FRAME_HOP_S`, or run coarser and interpolate onto the 0.1 s grid.
3. **Signals to emit** (output names):
   - `applause` = max(Applause, Clapping, Cheering, Crowd)
   - `speech` = Speech
   - `music` = max(Music, Singing, and the main instrument classes)
   - `gap_score` = clip(applause + 0.5·speech − music, 0, 1), smoothed with a 1.5 s median filter
4. **Device:** follow `settings.device`. Use CUDA when it is available, otherwise fall back to CPU, and log which device was used.
5. **Caching:** cache the results as `work_dir/<job>/signals_events.npz`, keyed by a hash of the analysis WAV. Use `SignalSet.save(path, cache_key=...)` and `SignalSet.load_cached(path, cache_key)` from task 01.

## Acceptance criteria
- On a synthetic fixture (tone music, then filtered pink-noise "applause", then tone), `gap_score` peaks inside the noise region.
- A 2-hour file runs on the GTX 1080 in under 5 minutes. Measure this and log it; it is a soft target.
- The CPU path works with no GPU present.

**Addendum — the "lite" tagger (`CS_EVENTS_MODEL=efficientat_mn10_as`):** EfficientAT mn10 (MobileNetV3, 5 M parameters, AudioSet mAP 0.471; MIT), exported to ONNX at image build (`docker/export_mn10.py`, which checks the graph against PyTorch on a test tone) and run on ONNX Runtime on the CPU (`signals/efficientat.py`): its log-mel (EfficientAT's `AugmentMelSTFT`, eval) in NumPy, streamed, from the source decoded at 32 kHz (the analysis WAV stops at 11 kHz). mn10 was trained on 10 s clips and outputs nonsense under ~3 s, so each 1 s window is repeated end to end to 10 s; windows every 0.2 s. The class indices are shared (`signals/audioset.py`), so the signals are the same four. Its raw values sit far lower than CNN14's (its 0.1 applause is CNN14's 0.64), and one window alone is jumpier, so before `combine`: speech and applause are smoothed (a 1 s median of the windows; music isn't: smoothed or held, it hid applause between songs), then each signal is calibrated onto CNN14's scale by quantile matching (`efficientat.CALIBRATION`, fitted on every frame of the three reference shows: the frames in its top x % get CNN14's top-x % values), so the cut rules' thresholds hold unchanged. With that, the reference shows split into exactly CNN14's tracks, every cut within 1.5 s of CNN14's (KEXP within 0.3 s). It is in the `livesplitter-lite` clone only.
