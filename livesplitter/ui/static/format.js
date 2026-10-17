// The export format and bitrate (saved settings, used by every export from then on).

import { get, put } from "./api.js";

const $ = (id) => document.getElementById(id);

// export/cut.py DEFAULT_BITRATE, in kbps
const DEFAULT_KBPS = { mp3: 192, aac: 192, opus: 128, vorbis: 192 };
const NAMES = { mp3: "MP3", aac: "AAC", opus: "Opus", vorbis: "Ogg Vorbis" };
// the format's square on the review page says which, briefly
const SHORT = { original: "Original", flac: "FLAC", mp3: "MP3", opus: "Opus", aac: "AAC", vorbis: "Vorbis" };

export function formatNote(fmt, kbps) {
  if (fmt === "original") return " in the source's format, cut without re-encoding.";
  if (fmt === "flac") return " as FLAC (lossless; from a lossy source it is bigger, not better).";
  const rate = kbps ?? DEFAULT_KBPS[fmt];
  return (
    ` as ${NAMES[fmt]} at ${rate} kbps, each track encoded once` +
    " (a source already in this format is cut without re-encoding)."
  );
}

// ``report(text, error)``: the page's message line.
export function setupFormat(report) {
  const fmt = $("export-format");
  const kbps = $("export-bitrate");

  function show(s) {
    fmt.value = s.export_format;
    const want = s.export_bitrate_kbps === null ? "" : String(s.export_bitrate_kbps);
    if (![...kbps.options].some((o) => o.value === want)) {
      kbps.append(new Option(`${want} kbps`, want)); // a value set outside the UI
    }
    kbps.value = want;
    const lossy = s.export_format in DEFAULT_KBPS;
    $("bitrate-label").hidden = !lossy;
    kbps.options[0].text = lossy ? `default (${DEFAULT_KBPS[s.export_format]} kbps)` : "default";
    $("format-note").textContent = formatNote(s.export_format, s.export_bitrate_kbps);
    $("format-caption").textContent = SHORT[s.export_format] ?? s.export_format;
    $("bitrate-caption").textContent = `${s.export_bitrate_kbps ?? DEFAULT_KBPS[s.export_format] ?? ""}k`;
  }

  async function save() {
    try {
      const saved = await put("/settings", {
        export_format: fmt.value,
        export_bitrate_kbps: kbps.value === "" ? null : Number(kbps.value),
      });
      show(saved);
      report("Export format saved: it applies to the next export.");
    } catch (e) {
      report(`Export format not saved: ${e.message}`, true);
    }
  }

  fmt.addEventListener("change", save);
  kbps.addEventListener("change", save);
  get("/settings")
    .then(show)
    .catch((e) => report(`Export format unknown: ${e.message}`, true));
}
