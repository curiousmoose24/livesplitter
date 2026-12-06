// Browser-side problems, sent to the server log (POST /ui/errors) and shown on the page:
// otherwise they're only in the browser's console, where nobody looks.
//
// A classic script, loaded before the page's modules: it also catches a module that
// fails to load or link (an old cached plan.js under a new review.js).
// - errors and unhandled promise rejections;
// - the page blocked: a timer that should tick every 0.5 s ran late by over 3 s, so
//   something kept the page busy. Reported with what led up to it: the last inputs and
//   app steps (window.livesplitterTrace) with how long before, the page's state, and
//   (Chrome) the scripts that ran long.
(() => {
  const MAX_REPORTS = 20; // per page load: a broken handler can fire on every frame
  const TICK_MS = 500;
  const BLOCKED_MS = 3000;
  const RECENT = 12; // inputs and app steps kept, the newest last
  let reports = 0;
  let lastInput = "page load";
  const recent = []; // [performance.now(), text]

  // A step of the app's own ("job opened", "waveform drawn"): kept for a freeze's report.
  function trace(text) {
    recent.push([performance.now(), String(text).slice(0, 200)]);
    if (recent.length > RECENT) recent.shift();
  }
  window.livesplitterTrace = trace;
  addEventListener("themechange", (e) => trace(`theme → ${e.detail.id} (${e.detail.scheme})`));
  addEventListener("litechange", (e) => trace(`lightweight graphics ${e.detail.on ? "on" : "off"}`));

  // The state a freeze happened in.
  function context() {
    const root = document.documentElement;
    const c = {
      theme: root.dataset.theme ?? null,
      scheme: root.dataset.scheme ?? null,
      lite: "lite" in root.dataset,
      embedded: root.classList.contains("embed"),
      window: `${innerWidth}x${innerHeight}`,
      pixel_ratio: devicePixelRatio,
      job: location.hash.replace(/^#job=/, "") || null,
      elements: document.getElementsByTagName("*").length,
      iframes: document.getElementsByTagName("iframe").length,
      dialog_open: !!document.querySelector("dialog[open]"),
      reduced_motion: matchMedia("(prefers-reduced-motion: reduce)").matches,
    };
    if (performance.memory) c.heap_mb = Math.round(performance.memory.usedJSHeapSize / 2 ** 20);
    return c;
  }

  // Chrome says which scripts made a frame long (Long Animation Frames); others don't.
  const longFrames = [];
  try {
    if (PerformanceObserver.supportedEntryTypes?.includes("long-animation-frame")) {
      new PerformanceObserver((list) => {
        for (const f of list.getEntries()) {
          longFrames.push(f);
          if (longFrames.length > 20) longFrames.shift();
        }
      }).observe({ type: "long-animation-frame", buffered: true });
    }
  } catch {
    /* not here */
  }
  function scriptsSince(t) {
    return longFrames
      .filter((f) => f.startTime + f.duration >= t)
      .flatMap((f) => [...(f.scripts ?? [])])
      .sort((a, b) => b.duration - a.duration)
      .slice(0, 10)
      .map((x) => `${Math.round(x.duration)} ms ${x.invoker || x.invokerType || "?"} ${(x.sourceURL || "").split("/").pop()}${x.sourceFunctionName ? ` ${x.sourceFunctionName}` : ""}`);
  }

  function describe(node) {
    if (!(node instanceof Element)) return String(node);
    const id = node.id ? `#${node.id}` : "";
    const cls = typeof node.className === "string" && node.className ? `.${node.className.trim().split(/\s+/).join(".")}` : "";
    const row = node.closest?.(".segment")?.dataset.i;
    const field = node.matches?.("select, input, textarea"); // its value, not all its options' text
    const text = ((field ? node.value : node.textContent) || "").replace(/\s+/g, " ").trim().slice(0, 30);
    return `${node.tagName.toLowerCase()}${id}${cls}${row !== undefined ? ` (row ${Number(row) + 1})` : ""}${text ? ` "${text}"` : ""}`;
  }

  function send(kind, message, stack, since = null) {
    if (reports >= MAX_REPORTS) return;
    reports += 1;
    const body = JSON.stringify({
      kind,
      message: String(message).slice(0, 2000),
      stack: String(stack || "").slice(0, 8000),
      page: location.pathname,
      last_input: lastInput.slice(0, 300),
      user_agent: navigator.userAgent.slice(0, 400),
      // when it began (a freeze: the last tick before it), the steps before, and how long before
      recent: recent.map(([t, text]) => `${((t - (since ?? performance.now())) / 1000).toFixed(1)} s ${text}`),
      context: context(),
      scripts: since === null ? [] : scriptsSince(since),
    });
    const blob = new Blob([body], { type: "application/json" });
    if (!navigator.sendBeacon?.("/ui/errors", blob)) {
      fetch("/ui/errors", { method: "POST", body, headers: { "Content-Type": "application/json" } }).catch(() => {});
    }
    const line = document.getElementById("message");
    if (line) {
      line.textContent = `Something went wrong (${message}). It was logged on the server.`;
      line.className = "message small error";
    }
  }

  addEventListener(
    "error",
    (e) => {
      const src = e.target && e.target !== window ? e.target.src || e.target.href : null;
      send("error", e.message || (src ? `could not load ${src}` : "unknown error"), e.error?.stack);
    },
    true, // capture: failed scripts and stylesheets don't bubble
  );
  addEventListener("unhandledrejection", (e) => {
    const r = e.reason;
    send("rejection", r?.message || String(r), r?.stack);
  });

  for (const type of ["click", "keydown", "change"]) {
    addEventListener(type, (e) => {
      lastInput = `${type}${type === "keydown" ? ` ${e.key}` : ""} on ${describe(e.target)}`;
      const t = e.target;
      const value = type === "change" && t instanceof Element
        ? (t.type === "checkbox" ? ` → ${t.checked ? "on" : "off"}` : "") // a select's value is in its description
        : ""; // prettier-ignore
      trace(lastInput + value);
    }, true); // prettier-ignore
  }

  // Hidden tabs run timers late on purpose: start over when the page shows again.
  let tick = performance.now();
  document.addEventListener("visibilitychange", () => (tick = performance.now()));
  setInterval(() => {
    const now = performance.now();
    const late = now - tick - TICK_MS;
    const began = tick + TICK_MS; // when the tick was due: the freeze had begun by then
    tick = now;
    if (late > BLOCKED_MS && document.visibilityState === "visible") {
      send("blocked", `the page was blocked for ${(late / 1000).toFixed(1)} s`, "", began);
    }
  }, TICK_MS);
})();
