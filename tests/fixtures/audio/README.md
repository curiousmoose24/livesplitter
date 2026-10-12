# Audio fixtures

Synthetic audio is generated inside the tests. Pretrained taggers (task 05) do not
recognize synthetic noise as applause, so the applause test needs a real recording; the
banter test (task 13) needs speech, so it uses text-to-speech.

| File | Source | Author | License |
|------|--------|--------|---------|
| `applause_cc0.opus` | 12 s excerpt (from 0:02), mono, Opus 40 kbps, of [Sound Effects - Applause after a concert](https://commons.wikimedia.org/wiki/File:Sound_Effects_-_Applause_after_a_concert.ogg) | Amada44 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `speech_tts.opus` | "Thank you so much, everybody. This next one is called Blue Lights." (4.5 s, mono, Opus 32 kbps), synthesized with [Piper](https://github.com/rhasspy/piper) 1.8 and the `en_US-ljspeech-high` voice, trained on the [LJ Speech](https://keithito.com/LJ-Speech-Dataset/) dataset | text-to-speech | LJ Speech is public domain; the text was written for this test |
