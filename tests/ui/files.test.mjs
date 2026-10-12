// The job's file details as the review page shows them (run by tests/ui/test_ui.py, or `node --test`).

import assert from "node:assert/strict";
import { test } from "node:test";

import { format, kind, size } from "../../concert_splitter/ui/static/files.js";

const file = (over) => ({ name: "a.flac", codec: "flac", has_video: false, sample_rate_hz: 44100,
  bit_depth: 16, channels: 2, ...over });

test("sizes", () => {
  assert.equal(size(512), "512 B");
  assert.equal(size(1.5 * 2 ** 20), "1.5 MB");
  assert.equal(size(330 * 2 ** 20), "330 MB");
  assert.equal(size(null), "—");
});

test("type names the codec, and the container when it differs", () => {
  assert.equal(kind(file()), "FLAC");
  assert.equal(kind(file({ name: "show.webm", codec: "opus" })), "Opus · .webm");
  assert.equal(kind(file({ name: "show.wav", codec: "pcm_s24le" })), "PCM · .wav");
  assert.equal(kind(file({ name: "show.mkv", codec: "aac", has_video: true })), "AAC · .mkv (video)");
});

test("format: rate, depth, channels", () => {
  assert.equal(format(file()), "44.1 kHz · 16-bit · stereo");
  assert.equal(format(file({ sample_rate_hz: 48000, bit_depth: null, channels: 1 })), "48 kHz · mono");
  assert.equal(format(file({ sample_rate_hz: null, bit_depth: null, channels: 6 })), "6 ch");
});
