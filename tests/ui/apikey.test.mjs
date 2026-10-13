// The setlist.fm key panel's status line (run by tests/ui/test_ui.py, or `node --test`).

import assert from "node:assert/strict";
import { test } from "node:test";

import { keyStatusText } from "../../concert_splitter/ui/static/apikey.js";

test("the status says where the key comes from, never the key", () => {
  assert.match(keyStatusText({ source: null, hint: null, check: null }), /No key/);
  const ui = keyStatusText({ source: "ui", hint: "…ab12", check: "accepted" });
  assert.match(ui, /ending ab12\) is saved here.*accepted/);
  assert.match(keyStatusText({ source: "environment", hint: "…zz99", check: null }), /\.env/);
  assert.match(keyStatusText({ source: "ui", hint: null, check: "unreachable" }), /^A key is saved here.*couldn't/);
});
