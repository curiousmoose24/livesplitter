// The running job's step text (run by tests/ui/test_ui.py, or `node --test`).

import assert from "node:assert/strict";
import { test } from "node:test";

import { amount, stepText } from "../../concert_splitter/ui/static/progress.js";

const step = (over) => ({ text: "Doing it", elapsed_s: 10, done: null, total: null, unit: "", eta_s: null, ...over });

test("amounts read naturally per unit", () => {
  assert.equal(amount(120 * 2 ** 20, 330 * 2 ** 20, "bytes"), "120 of 330 MB");
  assert.equal(amount(1.5 * 2 ** 20, null, "bytes"), "1.5 MB");
  assert.equal(amount(252, 7260, "s"), "4:12 of 2:01:00 of audio");
  assert.equal(amount(4200, 72000, "windows"), "4,200 of 72,000 windows");
});

test("a step shows its count, percentage and time left", () => {
  assert.equal(stepText(step()), "Doing it · 0:10");
  assert.equal(
    stepText(step({ done: 3, total: 12, unit: "songs", eta_s: 30 })),
    "Doing it — 3 of 12 songs (25%) · about 0:30 left",
  );
  // too early for a fair estimate: elapsed instead
  assert.equal(stepText(step({ elapsed_s: 1, done: 1, total: 12, unit: "songs", eta_s: 11 })),
    "Doing it — 1 of 12 songs (8%) · 0:01");
});
