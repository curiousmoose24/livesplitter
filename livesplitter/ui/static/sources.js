// The sites links can come from: yt-dlp's list (GET /sources), as the drop box's
// subtitle (a few well-known ones and how many more).

import { get } from "./api.js";

const $ = (id) => document.getElementById(id);

// Named first in the subtitle when this yt-dlp has them: where live sets get posted.
export const FEATURED = ["YouTube", "Bandcamp", "SoundCloud", "Vimeo", "archive.org", "Mixcloud", "Twitch"];

// ``sites`` names as yt-dlp gives them ("soundcloud", "archive.org video and audio"):
// the featured ones present, under their usual spelling, and how many others there are.
export function summary(sites) {
  const lower = sites.map((s) => s.toLowerCase());
  const found = FEATURED.filter((f) => lower.some((s) => s === f.toLowerCase() || s.startsWith(`${f.toLowerCase()} `)));
  const more = sites.length - found.length;
  if (!found.length) return `Links from ${sites.length} sites (yt-dlp)`;
  return `Links from ${found.join(", ")} and ${more.toLocaleString("en")} more sites (yt-dlp)`;
}

export async function setupSources() {
  try {
    const data = await get("/sources");
    $("sources-summary").textContent = summary(data.sites);
  } catch {
    /* the subtitle's generic text stays */
  }
}
