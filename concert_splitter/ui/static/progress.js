// What the worker is doing for a running job: its stages and the current step.

import { el } from "./api.js";
import { clock } from "./plan.js";

const MB = 1024 * 1024;

// "120 MB of 330 MB", "4:12 of 2:01:00 of audio", "4,200 of 72,000 windows"
export function amount(done, total, unit) {
  if (unit === "bytes") {
    const mb = (b) => (b / MB).toFixed(b < 10 * MB ? 1 : 0);
    return total ? `${mb(done)} of ${mb(total)} MB` : `${mb(done)} MB`;
  }
  if (unit === "s") return total ? `${clock(done)} of ${clock(total)} of audio` : clock(done);
  const n = (x) => Math.round(x).toLocaleString();
  return total ? `${n(done)} of ${n(total)} ${unit}` : `${n(done)} ${unit}`;
}

export function stepText(step) {
  let text = step.text;
  if (step.done !== null) {
    text += ` — ${amount(step.done, step.total, step.unit)}`;
    if (step.total) text += ` (${Math.floor((100 * step.done) / step.total)}%)`;
  }
  if (step.eta_s !== null && step.elapsed_s >= 3) text += ` · about ${clock(step.eta_s)} left`;
  else text += ` · ${clock(step.elapsed_s)}`;
  return text;
}

const MARK = { done: "✓", running: "▶", pending: "○", failed: "✗" };

export function progressView(p) {
  const stages = el(
    "ol",
    { class: "stages" },
    p.stages.map((s) =>
      el(
        "li",
        { class: `stage ${s.state}` },
        `${MARK[s.state]} ${s.label}`,
        s.elapsed_s === null ? null : el("span", { class: "muted" }, ` ${clock(s.elapsed_s)}`),
      ),
    ),
  );
  const step = p.step;
  const running = p.stages.find((s) => s.state === "running");
  const bar =
    step && step.total && step.done !== null
      ? el("progress", { max: step.total, value: step.done })
      : el("progress"); // indeterminate: no count for this step
  return el(
    "div",
    { class: "progress" },
    stages,
    el(
      "div",
      { class: "step" },
      bar,
      el("span", {}, step ? stepText(step) : `${running?.label ?? "Starting"}…`),
      el("span", { class: "muted" }, ` · ${clock(p.elapsed_s)} in total`),
    ),
  );
}
