// The job's files: what was imported and what the last export wrote, with their audio details.

import { el, get } from "./api.js";
import { clock } from "./plan.js";

const CODECS = {
  aac: "AAC", alac: "ALAC", flac: "FLAC", mp3: "MP3", opus: "Opus", vorbis: "Vorbis",
  wavpack: "WavPack", ape: "APE", ac3: "AC-3", eac3: "E-AC-3", dts: "DTS", truehd: "TrueHD",
};

export function size(bytes) {
  if (bytes === null) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let i = 0;
  while (bytes >= 1024 && i < units.length - 1) {
    bytes /= 1024;
    i += 1;
  }
  return `${bytes.toFixed(i === 0 || bytes >= 100 ? 0 : 1)} ${units[i]}`;
}

// "Opus · .webm", "FLAC", "PCM 24-bit · .wav", "AAC · .mp4 (video)"
export function kind(f) {
  const ext = f.name.includes(".") ? f.name.split(".").pop().toLowerCase() : "";
  let codec = f.codec ? (CODECS[f.codec] ?? f.codec) : "?";
  if (f.codec?.startsWith("pcm_")) codec = "PCM";
  const parts = [codec];
  if (ext && ext !== codec.toLowerCase()) parts.push(`.${ext}`);
  return parts.join(" · ") + (f.has_video ? " (video)" : "");
}

// "48 kHz · 24-bit · stereo"
export function format(f) {
  const parts = [];
  if (f.sample_rate_hz) parts.push(`${+(f.sample_rate_hz / 1000).toFixed(1)} kHz`);
  if (f.bit_depth) parts.push(`${f.bit_depth}-bit`);
  if (f.channels) parts.push({ 1: "mono", 2: "stereo" }[f.channels] ?? `${f.channels} ch`);
  return parts.join(" · ") || "—";
}

function row(label, f) {
  if (!f.exists) {
    return el(
      "tr",
      {},
      el("td", { class: "muted" }, label),
      el("td", { class: "source", title: f.path }, f.name),
      el("td", { colspan: 5, class: "muted" }, "file not found (moved or deleted)"),
    );
  }
  return el(
    "tr",
    {},
    el("td", { class: "muted" }, label),
    el("td", { class: "source", title: f.path }, f.name),
    el("td", {}, kind(f)),
    el("td", { class: "num" }, f.bitrate_kbps === null ? "—" : `${Math.round(f.bitrate_kbps)} kbps`),
    el("td", {}, format(f)),
    el("td", { class: "num" }, f.duration_s === null ? "—" : clock(f.duration_s)),
    el("td", { class: "num" }, size(f.size_bytes)),
  );
}

export async function showFiles(jobId) {
  const files = await get(`/jobs/${jobId}/files`);
  const rows = [];
  if (files.source) rows.push(row("Imported", files.source));
  if (files.audio) rows.push(row("Audio used", files.audio));
  files.tracks.forEach((t, i) => rows.push(row(i === 0 ? "Exported" : "", t)));
  if (files.tracks.length > 1) {
    const total = files.tracks.reduce((sum, t) => sum + (t.size_bytes ?? 0), 0);
    rows.push(
      el(
        "tr",
        { class: "total" },
        el("td", { colspan: 6, class: "muted" }, `${files.tracks.length} tracks`),
        el("td", { class: "num" }, size(total)),
      ),
    );
  }
  document.getElementById("files").replaceChildren(...rows);
  document.getElementById("files-none").hidden = files.tracks.length > 0;
}
