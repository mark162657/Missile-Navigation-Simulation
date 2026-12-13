// Application shell: theme, navigation, screen routing, and the shared mission
// store that carries a planned route from Planning → Mission → Report.

import { $, $$, toast } from "./util.js";
import { api } from "./api.js";
import { createSplitter } from "./splitter.js";
import { PlanningScreen } from "./planning.js";
import { MissionScreen } from "./mission.js";
import { ReportScreen } from "./report.js";

const SCREENS = {
  planning: { name: "Planning", crumb: "Route & mission configuration", ctor: PlanningScreen },
  mission: { name: "Mission Control", crumb: "Live telemetry & 3D flight deck", ctor: MissionScreen },
  report: { name: "Final Report", crumb: "Post-flight debrief & replay", ctor: ReportScreen },
};

class App {
  constructor() {
    this.store = {
      dems: [], profiles: [], engines: null,
      plan: null,          // planned route: { dem_name, start_gps, target_gps, trajectory, profile, config }
      mission: null,       // loaded telemetry: { id, frames, result }
      liveTrajectory: null,
    };
    this.screens = {};
    this.current = null;
    this.appEl = $("#app");
    this._boot();
  }

  async _boot() {
    this._initTheme();
    this._initNav();

    // Prefetch catalog so screens open instantly.
    try {
      const [dems, profiles, engines] = await Promise.all([
        api.dems(),
        api.profiles(),
        api.engines().catch(() => null),
      ]);
      this.store.dems = dems.filter((d) => !d.error);
      this.store.profiles = profiles;
      this.store.engines = engines;
    } catch (e) {
      toast(`Backend unreachable: ${e.message}`, "err");
    }

    const initial = (location.hash || "#planning").slice(1);
    this.go(SCREENS[initial] ? initial : "planning");
    window.addEventListener("hashchange", () => {
      const s = location.hash.slice(1);
      if (SCREENS[s] && s !== this.current) this.go(s);
    });
  }

  // --- theme ----------------------------------------------------------------
  _initTheme() {
    const saved = localStorage.getItem("gnc-theme");
    const theme = saved || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
    this._setTheme(theme);
    $$("[data-theme-set]").forEach((b) =>
      b.addEventListener("click", () => this._setTheme(b.dataset.themeSet)));
  }
  _setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("gnc-theme", theme);
    $$("[data-theme-set]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.themeSet === theme)));
    window.dispatchEvent(new CustomEvent("themechange", { detail: theme }));
  }

  // --- navigation -----------------------------------------------------------
  _initNav() {
    $$(".nav__item").forEach((b) =>
      b.addEventListener("click", () => this.go(b.dataset.screen)));
    $("#navToggle").addEventListener("click", () => {
      this.appEl.classList.toggle("nav-collapsed");
      requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
    });

    // Draggable right edge on the left navigation rail
    const navEl = $("#nav");
    if (navEl) {
      const navSplit = createSplitter({
        orientation: "vertical",
        target: document.documentElement,
        cssVar: "--nav-w",
        storageKey: "nav-w",
        defaultVal: 220,
        unit: "px",
        min: 164,
        max: 320,
        label: "Resize navigation sidebar",
        onResize: () => window.dispatchEvent(new Event("resize")),
      });
      navSplit.classList.add("nav__resizer");
      navEl.append(navSplit);
    }
  }

  // --- routing --------------------------------------------------------------
  go(id) {
    const def = SCREENS[id];
    if (!def) return;
    if (this.current && this.screens[this.current]) this.screens[this.current].deactivate?.();

    $$(".nav__item").forEach((b) => b.setAttribute("aria-current", b.dataset.screen === id ? "page" : "false"));
    $$(".screen").forEach((s) => (s.hidden = s.id !== `screen-${id}`));
    $("#screenName").textContent = def.name;
    $("#screenCrumb").textContent = def.crumb;
    this.setActions([]);
    $("#stageBannerMount").replaceChildren();

    if (!this.screens[id]) {
      const root = $(`#screen-${id}`);
      this.screens[id] = new def.ctor(root, this);
    }
    this.current = id;
    history.replaceState(null, "", `#${id}`);
    this.screens[id].activate?.();
  }

  navigateTo(id) { this.go(id); }

  // --- topbar actions (per-screen) ------------------------------------------
  setActions(nodes) {
    const host = $("#topbarActions");
    host.replaceChildren();
    [].concat(nodes).filter(Boolean).forEach((n) => host.appendChild(n));
  }
}

window.addEventListener("DOMContentLoaded", () => { window.app = new App(); });
