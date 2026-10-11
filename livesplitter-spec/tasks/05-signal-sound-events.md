# Task 05 — Sound-event signal (applause / speech / music)

## Goal
Produce frame-level probabilities that tell the decision engine where the gaps between songs are. This is the most useful signal in the system.

## Scope
Put this in `concert_splitter/signals/events.py`, with one entry point: `sound_event_signals(assets, settings) -> SignalSet`.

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
