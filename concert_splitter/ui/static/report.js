// Browser-side problems, sent to the server log (POST /ui/errors) and shown on the page:
// otherwise they're only in the browser's console, where nobody looks.
//
// A classic script, loaded before the page's modules: it also catches a module that
// fails to load or link (an old cached plan.js under a new review.js).
// - errors and unhandled promise rejections;
// - the page blocked: a timer that should tick every 0.5 s ran late by over 3 s, so
//   something kept the page busy. The input just before it is reported with it.
(() => {
  const MAX_REPORTS = 20; // per page load: a broken handler can fire on every frame
  const TICK_MS = 500;
  const BLOCKED_MS = 3000;
  let reports = 0;
  let lastInput = "page load";

  function describe(node) {
    if (!(node instanceof Element)) return String(node);
    const id = node.id ? `#${node.id}` : "";
    const cls = typeof node.className === "string" && node.className ? `.${node.className.trim().split(/\s+/).join(".")}` : "";
    const row = node.closest?.(".segment")?.dataset.i;
    const text = (node.textContent || node.value || "").replace(/\s+/g, " ").trim().slice(0, 30);
    return `${node.tagName.toLowerCase()}${id}${cls}${row !== undefined ? ` (row ${Number(row) + 1})` : ""}${text ? ` "${text}"` : ""}`;
  }

  function send(kind, message, stack) {
    if (reports >= MAX_REPORTS) return;
    reports += 1;
    const body = JSON.stringify({
      kind,
      message: String(message).slice(0, 2000),
      stack: String(stack || "").slice(0, 8000),
      page: location.pathname,
      last_input: lastInput.slice(0, 300),
      user_agent: navigator.userAgent.slice(0, 400),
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
    }, true); // prettier-ignore
  }

  // Hidden tabs run timers late on purpose: start over when the page shows again.
  let tick = performance.now();
  document.addEventListener("visibilitychange", () => (tick = performance.now()));
  setInterval(() => {
    const now = performance.now();
    const late = now - tick - TICK_MS;
    tick = now;
    if (late > BLOCKED_MS && document.visibilityState === "visible") {
      send("blocked", `the page was blocked for ${(late / 1000).toFixed(1)} s`, "");
    }
  }, TICK_MS);
})();
