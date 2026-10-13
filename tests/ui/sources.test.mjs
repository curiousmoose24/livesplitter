import assert from "node:assert/strict";
import { test } from "node:test";

import { matching, summary } from "../../concert_splitter/ui/static/sources.js";

const SITES = ["archive.org video and audio", "Bandcamp", "mixcloud", "soundcloud", "twitch", "vimeo", "YouTube", "Zype"];

test("the subtitle names the well-known sites present, then how many more", () => {
  assert.equal(
    summary(SITES),
    "Links from YouTube, Bandcamp, SoundCloud, Vimeo, archive.org, Mixcloud, Twitch and 1 more sites (yt-dlp)",
  );
  assert.equal(summary(["Zype", "10play"]), "Links from 2 sites (yt-dlp)");
  assert.equal(summary([...SITES.filter((s) => s !== "twitch"), ...Array(1500).fill("x")]),
    "Links from YouTube, Bandcamp, SoundCloud, Vimeo, archive.org, Mixcloud and 1,501 more sites (yt-dlp)");
});

test("the filter matches anywhere, ignoring case", () => {
  assert.deepEqual(matching(SITES, " CLOUD "), ["mixcloud", "soundcloud"]);
  assert.equal(matching(SITES, "").length, SITES.length);
});
