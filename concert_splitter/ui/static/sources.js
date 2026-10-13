// The sites links can come from: yt-dlp's list (GET /sources), as the drop box's
// subtitle (a few well-known ones and how many more) and a filterable list under it.

import { el, get } from "./api.js";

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

export function matching(sites, query) {
  const q = query.trim().toLowerCase();
  return q ? sites.filter((s) => s.toLowerCase().includes(q)) : sites;
}

export async function setupSources() {
  let data;
  try {
    data = await get("/sources");
  } catch {
    $("sources").hidden = true; // the subtitle's generic text stays
    return;
  }
  $("sources-summary").textContent = summary(data.sites);
  $("sources").querySelector("summary").textContent =
    `Show all ${data.sites.length.toLocaleString("en")} supported sites`;
  let shown = false;
  const show = () => {
    const hits = matching(data.sites, $("sources-filter").value);
    $("sources-list").replaceChildren(...hits.map((s) => el("li", {}, s)));
    $("sources-note").textContent =
      `${hits.length.toLocaleString("en")} of ${data.sites.length.toLocaleString("en")} · yt-dlp ${data.yt_dlp_version}` +
      " · a page with a plain audio or video link often works too";
  };
  $("sources").addEventListener("toggle", () => {
    if ($("sources").open && !shown) { shown = true; show(); } // built when first opened
  });
  $("sources-filter").addEventListener("input", show);
}
