// The setlist.fm API key: saved in the UI's settings, never shown again once saved.

import { get, put } from "./api.js";

const $ = (id) => document.getElementById(id);

// GET /settings' ``setlistfm_api_key``: {source: "ui" | "environment" | null, hint, check}
export function keyStatusText(status) {
  if (!status.source) return "No key: setlist.fm is not asked.";
  const which = status.hint ? ` (ending ${status.hint.slice(1)})` : "";
  const where =
    status.source === "ui"
      ? `A key${which} is saved here.`
      : `Using the key${which} from the container's environment (.env). A key saved here replaces it.`;
  if (status.check === "accepted") return `${where} setlist.fm accepted it.`;
  if (status.check === "unreachable") return `${where} setlist.fm couldn't be reached to check it.`;
  return where;
}

export function setupSetlistKey() {
  const input = $("setlistfm-key");
  const remove = $("setlistfm-remove");

  function say(text, error = false) {
    $("setlistfm-message").className = error ? "message small error" : "message small";
    $("setlistfm-message").textContent = text;
  }

  function show(status) {
    $("setlistfm-status").textContent = keyStatusText(status);
    remove.hidden = status.source !== "ui"; // the environment's key isn't ours to remove
    input.placeholder = status.source ? "paste a new key to replace it" : "paste the key";
  }

  async function send(key) {
    const saved = await put("/settings", { setlistfm_api_key: key });
    show(saved.setlistfm_api_key);
    return saved.setlistfm_api_key;
  }

  $("setlistfm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const key = input.value.trim();
    if (!key) return say("Paste a key first.", true);
    say("Checking the key with setlist.fm…");
    try {
      const status = await send(key);
      input.value = "";
      say(status.check === "unreachable" ? "Saved, but not checked: setlist.fm didn't answer." : "Saved.");
    } catch (e) {
      say(e.message.replace(/^\d+: /, ""), true); // input kept: fix a typo and retry
    }
  });

  remove.addEventListener("click", async () => {
    if (!confirm("Remove the setlist.fm key saved here?")) return;
    try {
      const status = await send(null);
      say(status.source ? "Removed: the environment's key is used again." : "Removed.");
    } catch (e) {
      say(e.message, true);
    }
  });

  get("/settings")
    .then((s) => show(s.setlistfm_api_key))
    .catch((e) => say(`Key status unknown: ${e.message}`, true));
}
