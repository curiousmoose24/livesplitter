// The waveform and its toolbar: one job's audio, one region per segment, cut handles.
//
// The review page shows it in its own page. On the job list it is docked at the bottom
// of the page and driven by the open job's editor (in that job's row, an iframe): the
// same code, talking to the editor through a small interface:
//
//   editor.onDrag(index, side, timeS, done)  a region edge was dragged ("start" | "end")
//   editor.onTime(timeS)                     the playhead moved
//   editor.jump(direction), editor.checkCut(), editor.split(), editor.undo()
//   editor.disabled()                        no edits now (the job is running)
//
// and the editor drives it with setRegions(list), now(), play(a, b), setTime(t),
// setUndo(enabled).

import WaveSurfer from "./vendor/wavesurfer-7.12.12/wavesurfer.esm.js";
import RegionsPlugin from "./vendor/wavesurfer-7.12.12/regions.esm.js";

import { el } from "./api.js";
import { clock } from "./plan.js";

const ARROW_SEEK_S = 5; // ← and →
const FOLLOW_KEY = "review.follow"; // this browser's choice, kept across pages and reloads
const MIN_HEIGHT_PX = 48;
// Zoom: steps of ×2 from the whole recording fitted to the width, up to this.
const MAX_PX_PER_S = 200;
// The wheel over the waveform zooms: one step per this much scrolling (a mouse notch is
// ~100; a trackpad sends many small ones), kept on the point under the pointer.
const WHEEL_STEP_PX = 100;

// Follow: the view scrolls with the playhead, keeping it centred. Off: the view stays
// where it was put (the line may run off it), handy while dragging cuts.
const scrollOptions = (follow) => ({ autoScroll: follow, autoCenter: follow });

function savedFollow() {
  try {
    return localStorage.getItem(FOLLOW_KEY) !== "0"; // on unless turned off
  } catch {
    return true; // storage blocked
  }
}

// Builds the waveform and its toolbar into ``root`` (emptied first) and loads the job's
// peaks and preview. Resolves once it can play.
// The waveform's colours: the theme's (style.css).
const colors = (style) => ({
  waveColor: style.getPropertyValue("--wave").trim(),
  progressColor: style.getPropertyValue("--progress").trim(),
  cursorColor: style.getPropertyValue("--accent").trim(),
});

export async function createWave(root, { jobId, duration, editor }) {
  const doc = root.ownerDocument;
  const res = await fetch(`/jobs/${jobId}/peaks`);
  if (!res.ok) throw new Error(`waveform: ${res.status}`);
  const data = await res.json();
  duration = duration || data.duration;

  const box = el("div", { class: "wave-box" });
  // the tracks' numbers and titles, in a strip above the waveform, each over its span
  // (following zoom and scroll; a track begun off to the left keeps its label in view)
  const labels = el("div", { class: "wave-labels", "aria-hidden": "true" });
  const play = el("button", { type: "button", title: "Play / pause (space)" }, "▶ Play");
  const time = el("span", { class: "time small" });
  const undo = el("button", { type: "button", title: "Undo (Ctrl+Z)", disabled: true }, "↶ Undo");
  const follow = el("input", { type: "checkbox" });
  follow.checked = savedFollow();
  const zoomOut = el("button", { type: "button", title: "Zoom out (−, or scroll down over the waveform)", "aria-label": "Zoom out" }, "−");
  const zoomIn = el("button", { type: "button", title: "Zoom in (+, or scroll up over the waveform)", "aria-label": "Zoom in" }, "+");
  const zoomLevel = el("span", { class: "zoom-level small muted", "aria-live": "polite" });
  const tool = (label, title, onclick) => el("button", { type: "button", title, onclick }, label);
  const bar = el(
    "div",
    { class: "transport" },
    play,
    tool("⏮ Cut", "Previous cut ([)", () => editor.jump(-1)),
    tool("Cut ⏭", "Next cut (])", () => editor.jump(1)),
    tool("◀▶ Check cut", "Play 5 s either side of the nearest cut (c)", () => editor.checkCut()),
    tool("✂ Split here", "Split the segment at the playhead (s)", () => editor.split()),
    undo,
    el("span", { class: "zoom", role: "group", "aria-label": "Zoom" }, zoomOut, zoomLevel, zoomIn),
    el("label", { class: "small", title: "Keep the playhead line in view while it plays (f)" },
       follow, " Follow playhead"), // prettier-ignore
    time,
  );
  root.replaceChildren(labels, box, bar);

  const style = getComputedStyle(doc.documentElement);
  const regions = RegionsPlugin.create();
  const ws = WaveSurfer.create({
    container: box,
    url: `/jobs/${jobId}/preview.mp3`,
    peaks: [Float32Array.from(data.peaks, (v) => v / data.scale)],
    duration,
    height: Math.max(MIN_HEIGHT_PX, box.clientHeight || 110),
    ...colors(style),
    cursorWidth: 2,
    barWidth: 2,
    barGap: 1,
    normalize: true,
    ...scrollOptions(follow.checked),
    plugins: [regions],
  });
  await new Promise((resolve, reject) => {
    ws.once("ready", resolve);
    ws.once("error", (e) => reject(e instanceof Error ? e : new Error(String(e))));
  });

  // a new theme (theme.js): drawn again in its colours
  const restyle = () => ws.setOptions(colors(getComputedStyle(doc.documentElement)));
  doc.defaultView.addEventListener("themechange", restyle);

  const now = () => ws.getCurrentTime();
  const setTime = (t) => ws.setTime(Math.min(Math.max(t, 0), duration));
  const setFollow = (on) => {
    follow.checked = on;
    ws.setOptions(scrollOptions(on));
    try {
      localStorage.setItem(FOLLOW_KEY, on ? "1" : "0");
    } catch {
      /* storage blocked: the choice lasts for this page only */
    }
  };

  // A dragged edge: index of its region, which side, where to. The editor decides.
  const dragged = (done) => (r, side) =>
    editor.onDrag(Number(r.id), side, side === "start" ? r.start : r.end, done);
  regions.on("region-update", dragged(false));
  regions.on("region-updated", dragged(true));
  ws.on("timeupdate", (t) => {
    time.textContent = `${clock(t, 1)} / ${clock(duration)}`;
    editor.onTime(t);
  });
  ws.on("play", () => (play.textContent = "⏸ Pause"));
  ws.on("pause", () => (play.textContent = "▶ Play"));
  play.addEventListener("click", () => ws.playPause());
  undo.addEventListener("click", () => editor.undo());
  // step 0: the whole recording fitted to the width (zoom out stops there); step k: ×2^k
  let step = 0;
  const fitPx = () => Math.max(1e-3, box.clientWidth / duration);
  const maxStep = () => Math.max(0, Math.ceil(Math.log2(MAX_PX_PER_S / fitPx())));
  const pxAt = (k) => (k === 0 ? fitPx() : Math.min(MAX_PX_PER_S, fitPx() * 2 ** k));
  // ``anchorX``: a point in the waveform's box (px) that stays on the same moment
  const setZoom = (k, anchorX = null) => {
    const from = step;
    step = Math.min(Math.max(k, 0), maxStep());
    const at = anchorX === null ? null : (ws.getScroll() + anchorX) / pxAt(from);
    const px = step === 0 ? 0 : pxAt(step);
    ws.zoom(px);
    if (at !== null) ws.setScroll(Math.max(0, at * pxAt(step) - anchorX));
    zoomLevel.textContent = step === 0 ? "×1" : `×${Math.round(px / fitPx())}`; // the last: capped
    zoomOut.disabled = step === 0;
    zoomIn.disabled = step >= maxStep();
  };
  zoomOut.addEventListener("click", () => setZoom(step - 1));
  zoomIn.addEventListener("click", () => setZoom(step + 1));
  setZoom(0);
  // Press and drag anywhere on the waveform: the playhead follows the pointer. (wavesurfer's
  // own dragToSeek never sees it: the regions lie over the whole waveform.) A region's edge
  // is a cut: dragging that is the regions plugin's, as before.
  const timeAt = (clientX) => {
    const px = ws.getWrapper().scrollWidth / duration;
    return (ws.getScroll() + clientX - box.getBoundingClientRect().left) / px;
  };
  const onHandle = (e) =>
    e.composedPath().some((n) => /\bregion-handle-(left|right)\b/.test(n.getAttribute?.("part") ?? ""));
  box.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || onHandle(e)) return;
    box.setPointerCapture(e.pointerId);
    box.classList.add("scrubbing");
    setTime(timeAt(e.clientX));
    const move = (ev) => setTime(timeAt(ev.clientX));
    const up = () => {
      box.classList.remove("scrubbing");
      box.removeEventListener("pointermove", move);
    };
    box.addEventListener("pointermove", move);
    box.addEventListener("pointerup", up, { once: true });
    box.addEventListener("pointercancel", up, { once: true });
  });
  let wheel = 0; // scrolling summed until a step's worth
  box.addEventListener(
    "wheel",
    (e) => {
      // sideways (a swipe, Shift+wheel) pans the zoomed waveform as before
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
      e.preventDefault(); // not the page (nor the browser's own zoom, for a pinch)
      const lines = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1; // to pixels
      wheel += e.deltaY * lines * (e.ctrlKey ? 4 : 1); // a pinch sends small deltas
      const steps = Math.trunc(wheel / WHEEL_STEP_PX);
      if (!steps) return;
      wheel -= steps * WHEEL_STEP_PX;
      setZoom(step - steps, e.clientX - box.getBoundingClientRect().left); // up: in
    },
    { passive: false },
  );
  follow.addEventListener("change", () => setFollow(follow.checked));
  // the box's height is the page's to set (the dock is resizable): the waveform follows
  const fit = new ResizeObserver(() => {
    const h = Math.max(MIN_HEIGHT_PX, Math.floor(box.clientHeight));
    if (h !== ws.options.height) ws.setOptions({ height: h });
  });
  fit.observe(box);

  // The strip's labels follow the waveform's zoom and scroll.
  let labelled = []; // {start, end, label}, as setRegions was given them
  const drawLabels = () => {
    const width = ws.getWrapper().scrollWidth || box.clientWidth;
    const pps = width / duration;
    const scroll = ws.getScroll();
    if (labels.children.length !== labelled.length) {
      labels.replaceChildren(...labelled.map(() => el("span")));
    }
    labelled.forEach((s, i) => {
      const span = labels.children[i];
      if (span.textContent !== s.label) span.textContent = s.label;
      span.title = s.label;
      // a track begun off to the left keeps its label in view, at the strip's left edge
      const left = Math.max(s.start * pps - scroll, 0);
      span.style.left = `${left}px`;
      const width = s.end * pps - scroll - left;
      span.style.width = `${Math.max(0, width)}px`;
      span.hidden = width <= 0; // scrolled away to the left
    });
  };
  for (const ev of ["scroll", "zoom", "redrawcomplete"]) ws.on(ev, drawLabels);
  new ResizeObserver(drawLabels).observe(labels);
  time.textContent = `${clock(0, 1)} / ${clock(duration)}`;

  return {
    duration,
    now,
    setTime,
    play: (a, b) => ws.play(a, b),
    playPause: () => ws.playPause(),
    pause: () => ws.pause(),
    toggleFollow: () => setFollow(!follow.checked),
    seekBy: (d) => setTime(now() + d),
    zoomBy: (d) => setZoom(step + d),
    setUndo: (enabled) => (undo.disabled = !enabled),
    // ``list``: per segment {start, end, color, label, tooltip}; the first segment's start
    // and the last one's end are the recording's: no handle there.
    setRegions(list) {
      let all = regions.getRegions();
      if (all.length !== list.length) {
        regions.clearRegions();
        list.forEach((s, i) =>
          regions.addRegion({
            id: String(i), start: s.start, end: s.end, drag: false,
            resizeStart: i > 0, resizeEnd: i < list.length - 1,
            minLength: s.minLength ?? 1, color: s.color,
          }), // prettier-ignore
        );
        all = regions.getRegions();
      }
      all.forEach((r, i) => {
        const s = list[i];
        if (r.start !== s.start || r.end !== s.end || r.color !== s.color) {
          r.setOptions({ start: s.start, end: s.end, color: s.color });
        }
        const left = r.element?.querySelector('[part~="region-handle-left"]');
        if (left && s.tooltip) left.title = s.tooltip; // hover a cut: why it is there
        if (left) left.style.display = i === 0 ? "none" : "";
        const right = r.element?.querySelector('[part~="region-handle-right"]');
        if (right) right.style.display = i === list.length - 1 ? "none" : "";
      });
      labelled = list.map((s) => ({ start: s.start, end: s.end, label: s.label ?? "" }));
      drawLabels();
    },
    destroy() {
      doc.defaultView?.removeEventListener("themechange", restyle);
      fit.disconnect();
      ws.destroy();
      root.replaceChildren();
    },
  };
}

// The keyboard: space play/pause, [ ] previous/next cut, c check, s split, f follow,
// + − zoom, ← → seek 5 s, Ctrl+Z undo. ``wave`` may be null (not loaded): the edits still go to the editor.
// How the focus got where it is: Tab (keyboard navigation) or a pointer. A button reached
// with Tab takes Space and Enter itself; one only clicked keeps the focus, and Space then
// plays rather than pressing it again (deleting or exporting twice).
let tabbing = false;
document.addEventListener("keydown", (e) => e.key === "Tab" && (tabbing = true), true);
document.addEventListener("pointerdown", () => (tabbing = false), true);

export function handleKey(e, wave, editor) {
  if (e.target.closest?.("input, select, textarea") || editor.disabled()) return false;
  const control = e.target.closest?.("button, a, summary");
  if (control && (e.key === " " || e.key === "Enter") && (tabbing || e.key === "Enter")) return false;
  if ((e.ctrlKey || e.metaKey) && e.key === "z") {
    e.preventDefault();
    editor.undo();
    return true;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return false;
  const actions = {
    " ": () => wave?.playPause(),
    "[": () => editor.jump(-1),
    "]": () => editor.jump(1),
    c: () => editor.checkCut(),
    s: () => editor.split(),
    f: () => wave?.toggleFollow(),
    "+": () => wave?.zoomBy(1),
    "=": () => wave?.zoomBy(1), // + without Shift
    "-": () => wave?.zoomBy(-1),
    ArrowLeft: () => wave?.seekBy(-ARROW_SEEK_S),
    ArrowRight: () => wave?.seekBy(ARROW_SEEK_S),
  };
  const action = actions[e.key];
  if (!action) return false;
  e.preventDefault();
  action();
  return true;
}
