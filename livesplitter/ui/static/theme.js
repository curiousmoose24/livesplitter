// The colour theme and lightweight graphics: this browser's choices (Settings), applied
// before the page draws.
// A classic script in each page's <head>, so there is no flash of the default colours.
// It sets <html data-theme> (style.css has each theme's colours) and <html data-scheme>
// ("light" | "dark": the rules that differ by brightness key off it). "system" follows
// the system's light or dark setting, live. A change in one page (the job list's
// Settings) reaches the others, the open job's page in its row too, by the storage event.
// Lightweight graphics sets <html data-lite>: no transitions, animations or blur (style.css),
// and the page's own timed fades and smooth scrolls are skipped (list.js motionOff).
(() => {
  const KEY = "livesplitter.theme";
  const LITE_KEY = "livesplitter.lite"; // "1": lightweight graphics
  // [id, name, scheme]; "system": light or dark as the system is
  const THEMES = [
    ["system", "System (light or dark)", null],
    ["light", "Light", "light"],
    ["dark", "Dark", "dark"],
    ["catppuccin-latte", "Catppuccin Latte", "light"],
    ["catppuccin-frappe", "Catppuccin Frappé", "dark"],
    ["catppuccin-macchiato", "Catppuccin Macchiato", "dark"],
    ["catppuccin-mocha", "Catppuccin Mocha", "dark"],
    ["nord", "Nord", "dark"],
    ["nord-light", "Nord Light", "light"],
    ["dracula", "Dracula", "dark"],
    ["gruvbox-dark", "Gruvbox Dark", "dark"],
    ["gruvbox-light", "Gruvbox Light", "light"],
    ["solarized-dark", "Solarized Dark", "dark"],
    ["solarized-light", "Solarized Light", "light"],
    ["tokyo-night", "Tokyo Night", "dark"],
    ["rose-pine", "Rosé Pine", "dark"],
  ];
  const system = matchMedia("(prefers-color-scheme: dark)");

  function stored() {
    try {
      const id = localStorage.getItem(KEY);
      return THEMES.some(([t]) => t === id) ? id : "system";
    } catch {
      return "system"; // storage blocked: the default
    }
  }

  function apply(id) {
    const scheme = THEMES.find(([t]) => t === id)[2] ?? (system.matches ? "dark" : "light");
    const root = document.documentElement;
    if (root.dataset.theme === id && root.dataset.scheme === scheme) return;
    root.dataset.theme = id;
    root.dataset.scheme = scheme;
    window.dispatchEvent(new CustomEvent("themechange", { detail: { id, scheme } }));
  }

  function storedLite() {
    try {
      return localStorage.getItem(LITE_KEY) === "1";
    } catch {
      return false;
    }
  }

  function applyLite(on) {
    const root = document.documentElement;
    if ("lite" in root.dataset === on) return;
    if (on) root.dataset.lite = "";
    else delete root.dataset.lite;
    window.dispatchEvent(new CustomEvent("litechange", { detail: { on } }));
  }

  window.livesplitterTheme = {
    THEMES: THEMES.map(([id, name, scheme]) => ({ id, name, scheme })),
    get: stored,
    set(id) {
      if (!THEMES.some(([t]) => t === id)) throw new RangeError(`no theme ${id}`);
      try {
        localStorage.setItem(KEY, id);
      } catch {
        /* this page only */
      }
      apply(id);
    },
    lite: storedLite,
    setLite(on) {
      try {
        localStorage.setItem(LITE_KEY, on ? "1" : "0");
      } catch {
        /* this page only */
      }
      applyLite(on);
    },
  };
  apply(stored());
  applyLite(storedLite());
  system.addEventListener("change", () => apply(stored()));
  window.addEventListener("storage", (e) => {
    if (e.key === KEY) apply(stored());
    if (e.key === LITE_KEY) applyLite(storedLite());
  });
})();
