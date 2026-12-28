// Mission Control — full-bleed flight command deck (no draggable widgets).
// Top Hero Stage (~65% height): large 3D Chase/Seeker/Orbit Flight View + 2D Tactical Map
// with 1-click Split / 3D Focus / Map Focus switching.
// Bottom Instrument Deck (~35% height): PFD | Live In-Place Flight Monitor | Deviation Charts.
//
// The Flight Monitor builds its DOM once and patches values/bars in-place on every
// frame, so hovering or expanding <details> NEVER freezes live telemetry updates.

import { el, $, clear, toast, nf, fmtDist, fmtLat, fmtLon } from "./util.js";
import { api, connectLive } from "./api.js";
import { createSplitter } from "./splitter.js";
import { MapPanel } from "./map_panel.js";
import { Viewer3D } from "./viewer3d.js";
import { PFD } from "./pfd.js";
import { MiniChart } from "./charts.js";
import { StageBanner } from "./stagebanner.js";
import { Player } from "./player.js";
import { terminalPullupGps } from "./guidance.js";

const SPEEDS = [1, 2, 5, 10];
const CAM_MODES = [
  { id: "chase", label: "Chase", title: "Follow missile (drag to orbit, click again to recenter)" },
  { id: "seeker", label: "Seeker", title: "First-person nose seeker HUD" },
  { id: "overview", label: "Overview", title: "Frame full mission route" },
];

export class MissionScreen {
  constructor(root, app) {
    this.root = root;
    this.app = app;
    this.built = false;
    this.player = null;
    this.live = null;
    this._armedPlan = null;
    this.runState = "empty"; // 'empty' | 'ready' | 'running' | 'done'
    this.stageLayout = "split"; // 'split' | '3d' | 'map'
    this.monTab = "Navigation";
    this.wind = null;
    this.missileLabel = "TLAM-01";
    this.viewFactor = 1;
    this._monRaf = null;
    this._monFrame = null;
  }

  activate() {
    if (!this.built) this._build();
    this._mountBanner();
    this._syncToPlan();
    this._invalidateViews();
  }

  deactivate() {
    this.player?.pause();
    if (this._monRaf != null) { cancelAnimationFrame(this._monRaf); this._monRaf = null; }
    if (this.live) {
      this.live.stop(); this.live = null; this._planning = false;
      if (this.runState === "running") this.runState = "done";
    }
  }

  _invalidateViews() {
    requestAnimationFrame(() => {
      this.map?.invalidate();
      this.viewer?.invalidate();
    });
  }

  _syncToPlan() {
    const plan = this.app.store.plan;
    if (!plan) {
      if (this.live) { this.live.stop(); this.live = null; }
      this._armedPlan = null;
      this.runState = "empty";
      this.map?.setPullup(null); this.viewer?.setPullup(null);
      this.map?.setInfo("<b>No route armed</b> — plan a mission first");
      this._refreshActions();
      this._updateMonitorEmpty();
      return;
    }
    if (plan !== this._armedPlan) {
      this._armedPlan = plan;
      this._prepareLive(plan);
    }
    this._refreshActions();
  }

  _mountBanner() {
    const mount = $("#stageBannerMount");
    clear(mount);
    this.banner = new StageBanner(mount);
    if (this.player?.current) this.banner.update(this.player.current);
  }

  // --- Full-Bleed Command Center Layout (Zero Widgets) ----------------------
  _build() {
    this.root.replaceChildren();

    // 1. 3D Flight View pane
    const canvas = el("canvas");
    this.viewHud = el("div", { class: "instr__hud instr__hud--bl mono" });
    this.camModeBtns = {};
    const camSeg = el("div", { class: "seg", role: "tablist", "aria-label": "3D camera mode" },
      CAM_MODES.map((m) => {
        const b = el("button", {
          type: "button", class: "seg__btn", role: "tab",
          "aria-selected": String(m.id === "chase"), text: m.label, title: m.title,
          onClick: () => this.viewer?.setCameraMode(m.id),
        });
        this.camModeBtns[m.id] = b;
        return b;
      }),
    );

    const viewMenu = el("div", { class: "view-menu", hidden: true }, [
      viewToggle("Planned route", true, (on) => { this.viewer.showPlanned = on; this.viewer.invalidate(); }),
      viewToggle("Flown path", true, (on) => { this.viewer.showFlown = on; this.viewer.invalidate(); }),
      el("div", { class: "map-menu__sep" }),
      viewToggle("Block Va Stealth Black", false, (on) => { this.viewer.stealthLivery = on; this.viewer.invalidate(); }),
    ]);
    const viewBtn = icon("tune", "View options", (e) => {
      e.stopPropagation();
      viewMenu.hidden = !viewMenu.hidden;
    });
    document.addEventListener("pointerdown", (e) => {
      if (!viewMenu.hidden && !viewMenu.contains(e.target) && !viewBtn.contains(e.target)) viewMenu.hidden = true;
    });

    this.viewerPane = el("section", { class: "mc-pane mc-pane--3d" }, [
      el("div", { class: "instr" }, [
        canvas,
        el("div", { class: "instr__controls" }, [
          camSeg,
          viewBtn,
          icon("open_in_full", "Toggle fullscreen 3D view", () => {
            this.viewerPane.classList.toggle("is-fullscreen-pane");
            this._invalidateViews();
          }),
        ]),
        viewMenu,
        el("div", { class: "instr__hud instr__hud--br", html: "<b>Drag</b> orbit · <b>scroll</b> zoom" }),
        this.viewHud,
        el("div", { class: "instr__legend" }, [
          leg("--c-planned", "Planned", false),
          leg("--c-boost", "Boost"),
          leg("--c-actual", "Cruise"),
          leg("--c-terminal", "Terminal"),
        ]),
      ]),
    ]);

    this.viewer = new Viewer3D(canvas);
    this.viewer.label = this.missileLabel;
    this.viewer.onModeChange = (mode) => {
      for (const [id, btn] of Object.entries(this.camModeBtns)) {
        btn.setAttribute("aria-selected", String(id === mode));
      }
    };

    // 2. 2D Tactical Map pane
    this.mapPane = el("section", { class: "mc-pane mc-pane--map" });
    const mapExpand = icon("open_in_full", "Toggle fullscreen map", () => {
      this.mapPane.classList.toggle("is-fullscreen-pane");
      this._invalidateViews();
    });
    this.map = new MapPanel(this.mapPane, { legend: "mission", extraControls: [mapExpand] });

    this.stageRow = el("div", { class: "mc-stage", dataset: { layout: this.stageLayout } });
    const stageSplit = createSplitter({
      orientation: "vertical",
      target: this.stageRow,
      cssVar: "--mc-3d-w",
      storageKey: "mc-3d-w",
      defaultVal: 58,
      unit: "%",
      min: 22,
      max: 80,
      label: "Resize 3D view and tactical map",
      onResize: () => this._invalidateViews(),
    });
    this.stageRow.append(this.viewerPane, stageSplit, this.mapPane);

    // 3. Bottom Instrument Deck: PFD | In-Place Flight Monitor | Deviation Charts
    const pfdHost = el("div", { class: "mc-pfd-host" });
    this.pfd = new PFD(pfdHost);
    const pfdBay = el("section", { class: "mc-bay mc-bay--pfd" }, [
      el("div", { class: "pane-bar" }, [
        el("span", { class: "mi pane-bar__icon", text: "explore" }),
        el("span", { class: "pane-bar__title", text: "Primary Flight Display" }),
      ]),
      pfdHost,
    ]);

    // Flight monitor bay (persistent DOM, live in-place updates!)
    const tabs = ["Navigation", "Controls", "Weather"];
    this.monTabBtns = {};
    const tabbar = el("div", { class: "mc-mon-tabs", role: "tablist", "aria-label": "Flight monitor sections" },
      tabs.map((t) => {
        const b = el("button", {
          type: "button", class: "mc-mon-tab", role: "tab",
          "aria-selected": String(t === this.monTab), text: t,
          onClick: () => this._setMonTab(t),
        });
        this.monTabBtns[t] = b;
        return b;
      }),
    );

    this.monEmpty = el("div", { class: "state" }, [
      el("span", { class: "mi", text: "monitoring" }),
      el("span", { class: "state__title", text: "No telemetry" }),
      (this.monEmptyMsg = el("span", { class: "state__msg", text: "Plan a route, then launch." })),
    ]);

    this._buildMonitorDOM();
    this.monScroll = el("div", { class: "mission-monitor", id: "mission-monitor", role: "tabpanel" }, [
      this.monEmpty,
      this.monPanels.Navigation,
      this.monPanels.Controls,
      this.monPanels.Weather,
    ]);

    const monBay = el("section", { class: "mc-bay mc-bay--monitor" }, [
      el("div", { class: "pane-bar" }, [
        el("span", { class: "mi pane-bar__icon", text: "monitoring" }),
        el("span", { class: "pane-bar__title", text: "Flight Monitor" }),
        el("span", { class: "pane-bar__spacer" }),
        tabbar,
      ]),
      this.monScroll,
    ]);

    // Deviation charts bay
    const chartsGrid = el("div", { class: "mission-charts" });
    this.charts = {
      pos: new MiniChart(chartsGrid, { title: "Position error", unit: "m", color: "--c-actual", threshold: 50 }),
      alt: new MiniChart(chartsGrid, { title: "Altitude error", unit: "m", color: "--primary" }),
      agl: new MiniChart(chartsGrid, { title: "Height AGL", unit: "m", color: "--success" }),
      spd: new MiniChart(chartsGrid, { title: "Ground speed", unit: "m/s", color: "--warn" }),
    };
    const chartsBay = el("section", { class: "mc-bay mc-bay--charts" }, [
      el("div", { class: "pane-bar" }, [
        el("span", { class: "mi pane-bar__icon", text: "show_chart" }),
        el("span", { class: "pane-bar__title", text: "Navigation & Guidance Deviation" }),
      ]),
      el("div", { class: "mc-charts-scroll" }, [chartsGrid]),
    ]);

    const deckRow = el("div", { class: "mc-deck" });
    const pfdSplit = createSplitter({
      orientation: "vertical",
      target: deckRow,
      cssVar: "--mc-pfd-w",
      storageKey: "mc-pfd-w",
      defaultVal: 292,
      unit: "px",
      min: 205,
      max: () => Math.max(300, Math.round(deckRow.getBoundingClientRect().width * 0.40)),
      label: "Resize Primary Flight Display",
      onResize: () => window.dispatchEvent(new Event("resize")),
    });
    const chartsSplit = createSplitter({
      orientation: "vertical",
      target: deckRow,
      cssVar: "--mc-charts-w",
      storageKey: "mc-charts-w",
      defaultVal: 35,
      unit: "%",
      min: 18,
      max: 55,
      invert: true,
      label: "Resize Flight Monitor and Deviation Charts",
      onResize: () => window.dispatchEvent(new Event("resize")),
    });
    deckRow.append(pfdBay, pfdSplit, monBay, chartsSplit, chartsBay);

    const shell = el("div", { class: "mc-layout" });
    const deckSplit = createSplitter({
      orientation: "horizontal",
      target: shell,
      cssVar: "--mc-stage-h",
      storageKey: "mc-stage-h",
      defaultVal: 64,
      unit: "%",
      min: 30,
      max: 82,
      label: "Resize top visual stage and bottom instrument deck",
      onResize: () => { this._invalidateViews(); window.dispatchEvent(new Event("resize")); },
    });
    shell.append(this.stageRow, deckSplit, deckRow);
    this.root.append(shell);
    this._updateMonitorEmpty();
    this.built = true;
  }

  _setStageLayout(layout) {
    this.stageLayout = layout;
    if (this.stageRow) this.stageRow.dataset.layout = layout;
    if (this.layoutSeg) {
      Array.from(this.layoutSeg.children).forEach((b) =>
        b.setAttribute("aria-selected", String(b.dataset.layout === layout)));
    }
    this._invalidateViews();
  }

  _setMonTab(tab) {
    this.monTab = tab;
    for (const [k, btn] of Object.entries(this.monTabBtns)) {
      btn.setAttribute("aria-selected", String(k === tab));
    }
    const hasFrame = !!this.player?.current;
    for (const [k, pane] of Object.entries(this.monPanels)) {
      pane.hidden = !hasFrame || k !== tab;
    }
  }

  // --- Persistent In-Place Flight Monitor DOM (NEVER freezes on hover!) -----
  _buildMonitorDOM() {
    const r = (this._monRefs = {});
    const mkKv = (key, label) => {
      const v = el("span", { class: "kv__v", text: "—" });
      r[key] = v;
      return el("div", { class: "kv" }, [el("span", { class: "kv__k", text: label }), v]);
    };
    const mkBar = (key, label, min, max, digits = 2) => {
      const signed = min < 0 && max > 0;
      const valEl = el("span", { class: "mon-bar__val mono", text: "—" });
      const fillEl = el("i", { class: "mon-bar__fill" });
      const zeroEl = signed ? el("i", { class: "mon-bar__zero", style: { left: `${clamp01((0 - min) / (max - min)) * 100}%` } }) : null;
      const node = el("div", { class: "mon-bar" }, [
        el("div", { class: "mon-bar__head" }, [el("span", { class: "mon-bar__label", text: label }), valEl]),
        el("div", { class: "mon-bar__track" }, [zeroEl, fillEl]),
      ]);
      r[key] = { valEl, fillEl, min, max, digits, signed };
      return node;
    };
    const mkDetails = (title, body, open = false, metaEl = null) => {
      const d = el("details", { class: "mon-details" });
      if (open) d.setAttribute("open", "");
      const titleEl = el("span", { text: title });
      const sumChildren = [el("span", { class: "mi", text: "chevron_right" }), titleEl];
      if (metaEl) sumChildren.push(metaEl);
      d.append(
        el("summary", { class: "mon-details__summary" }, sumChildren),
        el("div", { class: "mon-details__body" }, body),
      );
      d._titleEl = titleEl;
      return d;
    };
    this._pidBoxes = new Map();
    this._ensurePidBox = (id, title) => {
      let box = this._pidBoxes.get(id);
      if (box) return box;
      const prefix = `pid_${id}`;
      const metaEl = el("span", { class: "mon-details__meta mono", text: "" });
      const d = mkDetails(title, [
        mkKv(`${prefix}_gains`, "Gains Kp · Ki · Kd"),
        mkBar(`${prefix}_p`, "P term", -1, 1, 3),
        mkBar(`${prefix}_i`, "I term", -1, 1, 3),
        mkBar(`${prefix}_d`, "D term", -1, 1, 3),
        mkBar(`${prefix}_out`, "Output (clamped)", -1, 1, 3),
        mkKv(`${prefix}_err`, "Error"),
        mkKv(`${prefix}_int`, "Integrator"),
        mkKv(`${prefix}_lim`, "Output limits"),
      ], true, metaEl);
      box = { el: d, prefix, metaEl, titleEl: d._titleEl };
      this._pidBoxes.set(id, box);
      r.pid_list.append(d);
      return box;
    };

    // Navigation panel
    r.kalman_box = mkDetails("Kalman filter · state & covariance", [
      subLabel("Fused estimate · ENU (m, m/s)"),
      mkKv("kf_pos", "Position E · N · U"),
      mkKv("kf_vel", "Velocity E · N · U"),
      subLabel("1σ uncertainty (√diag P)"),
      mkKv("kf_spos", "Position σ  E · N · U"),
      mkKv("kf_svel", "Velocity σ  E · N · U"),
      mkKv("kf_sh", "Horizontal position σ"),
      mkKv("kf_s3d", "3-D position σ"),
      mkKv("kf_sv3d", "3-D velocity σ"),
      mkKv("kf_q", "Process noise σ"),
    ], true);

    r.tercom_box = mkDetails("TERCOM · terrain matching", [
      mkBar("tc_corr", "Correlation (NCC)", 0, 1, 3),
      mkKv("tc_status", "Status"),
      mkKv("tc_match", "Match found"),
      mkKv("tc_rough", "Terrain roughness"),
      mkKv("tc_thresh", "Roughness threshold"),
      mkKv("tc_fixes", "Fixes accepted"),
      mkKv("tc_win", "Search window"),
      mkKv("tc_acc", "Lateral accuracy"),
      mkKv("tc_rate", "Update rate"),
      mkKv("tc_pos", "Matched position"),
    ], false);

    r.nav_box = mkDetails("GPS · INS timing", [
      mkKv("nav_gps_hz", "GPS update rate"),
      mkKv("nav_gps_fix", "GPS fixes accepted"),
      mkKv("nav_ins_hz", "INS integration rate"),
      mkKv("nav_ins_dist", "INS distance integrated"),
    ], false);

    r.nav_note = el("p", { class: "hint", style: { marginTop: "8px" }, text: "Live EKF / TERCOM / GPS internals stream from the simulation; recorded flights log fused state only." });

    const navPane = el("div", { hidden: true }, [
      sectionTitle("Fused estimate · EKF"),
      mkKv("est_lat", "Est latitude"),
      mkKv("est_lon", "Est longitude"),
      mkKv("est_alt", "Est altitude"),
      sectionTitle("Estimate vs truth"),
      mkKv("err_pos", "Position error"),
      mkKv("err_alt", "Altitude error"),
      sectionTitle("Sensor fusion status"),
      mkKv("flg_gps", "GPS"),
      mkKv("flg_tercom", "TERCOM"),
      mkKv("flg_ins", "INS"),
      mkKv("prog_flown", "Distance flown"),
      mkKv("prog_tgt", "To target"),
      r.kalman_box,
      r.tercom_box,
      r.nav_box,
      r.nav_note,
    ]);

    // Controls panel
    r.c_talt_row = mkKv("c_talt", "Target altitude");
    r.c_tspd_row = mkKv("c_tspd", "Target speed");
    r.c_vscmd_row = mkKv("c_vscmd", "Vertical-speed command");
    r.ctrl_boost_box = el("div", { hidden: true }, [
      sectionTitle("Boost actuation"),
      mkKv("c_boost_prop", "Propulsion"),
    ]);
    r.ctrl_cmd_box = el("div", {}, [
      sectionTitle("Autopilot commands"),
      mkBar("c_thr", "Throttle", 0, 1, 2),
      mkBar("c_turn", "Turn accel", -50, 50, 2),
      mkBar("c_climb", "Climb accel", -50, 50, 2),
      r.c_talt_row,
      r.c_tspd_row,
      r.c_vscmd_row,
    ]);
    r.pid_phase_badge = el("span", { class: "mon-phase-badge mono", text: "—" });
    r.pid_head = el("div", { class: "mon-pid-head", hidden: true }, [
      el("span", { class: "label", text: "Active PID controllers" }),
      r.pid_phase_badge,
    ]);
    r.pid_list = el("div", {});
    r.ctrl_note = el("p", { class: "hint", style: { marginTop: "8px" }, text: "Autopilot / PID output is available on the live simulation stream." });

    const ctrlPane = el("div", { hidden: true }, [
      sectionTitle("Guidance state"),
      mkKv("g_stage", "Flight stage"),
      mkKv("g_law", "Guidance law"),
      mkKv("g_yaw", "Heading (yaw)"),
      mkKv("g_fpa", "Flight-path angle"),
      mkKv("g_pitch", "Pitch"),
      mkKv("g_roll", "Roll"),
      r.ctrl_boost_box,
      r.ctrl_cmd_box,
      r.pid_head,
      r.pid_list,
      sectionTitle("Velocity vector (ENU)"),
      mkKv("v_e", "East"),
      mkKv("v_n", "North"),
      mkKv("v_u", "Vertical"),
      mkKv("v_gs", "Ground speed"),
      r.ctrl_note,
    ]);

    // Weather panel
    r.w_wind_box = el("div", {}, [
      mkKv("w_spd", "Reference speed"),
      mkKv("w_dir", "Wind from"),
      mkKv("w_turb", "Turbulence"),
    ]);
    r.w_note = el("p", { class: "hint", text: "Wind field not recorded for this flight." });

    const weatherPane = el("div", { hidden: true }, [
      sectionTitle("Wind field"),
      r.w_wind_box,
      r.w_note,
      sectionTitle("Local conditions"),
      mkKv("w_alt", "Altitude MSL"),
      mkKv("w_agl", "Height AGL"),
      mkKv("w_gnd", "Ground elev."),
    ]);

    this.monPanels = { Navigation: navPane, Controls: ctrlPane, Weather: weatherPane };
  }

  _updateMonitorEmpty() {
    if (!this.monEmpty) return;
    this.monEmpty.hidden = false;
    this.monEmptyMsg.textContent = this.app.store.plan
      ? "Press Launch to fly the armed route."
      : "Plan a route, then launch.";
    for (const pane of Object.values(this.monPanels)) pane.hidden = true;
  }

  _patchMonitor(f) {
    if (!f || !this._monRefs) return;
    this.monEmpty.hidden = true;
    for (const [k, pane] of Object.entries(this.monPanels)) {
      pane.hidden = k !== this.monTab;
    }

    const r = this._monRefs;
    const setKv = (key, text, tone = "") => {
      const node = r[key];
      if (!node) return;
      if (node.textContent !== text) node.textContent = text;
      const cls = tone ? `kv__v is-${tone}` : "kv__v";
      if (node.className !== cls) node.className = cls;
    };
    const setBar = (key, value, tone = "", min = null, max = null) => {
      const b = r[key];
      if (!b) return;
      const lo = min != null ? min : b.min;
      const hi = max != null ? max : b.max;
      const span = (hi - lo) || 1;
      const frac = clamp01((value - lo) / span);
      const signed = lo < 0 && hi > 0;
      const zeroFrac = clamp01((0 - lo) / span);
      const left = signed ? Math.min(frac, zeroFrac) : 0;
      const width = signed ? Math.abs(frac - zeroFrac) : frac;
      const fillColor = tone === "ok" ? "--success" : tone === "warn" ? "--warn" : "--primary";

      b.valEl.textContent = nf(value, b.digits);
      b.valEl.className = `mon-bar__val mono ${tone ? "is-" + tone : ""}`;
      b.fillEl.style.left = `${(left * 100).toFixed(2)}%`;
      b.fillEl.style.width = `${(width * 100).toFixed(2)}%`;
      b.fillEl.style.background = `var(${fillColor})`;
    };

    // Navigation values
    setKv("est_lat", fmtLat(f.est.lat));
    setKv("est_lon", fmtLon(f.est.lon));
    setKv("est_alt", `${nf(f.est.alt)} m`);
    setKv("err_pos", `${nf(f.err.pos_m, 1)} m`, f.err.pos_m > 100 ? "danger" : f.err.pos_m > 50 ? "warn" : "ok");
    setKv("err_alt", `${nf(f.err.alt_m, 1)} m`, Math.abs(f.err.alt_m) > 30 ? "warn" : "ok");
    setKv("flg_gps", f.flags.gps ? "VALID" : "NO FIX", f.flags.gps ? "ok" : "danger");
    setKv("flg_tercom", f.flags.tercom ? "MATCHING" : "STANDBY", f.flags.tercom ? "ok" : "");
    setKv("flg_ins", "DEAD-RECKON");
    setKv("prog_flown", fmtDist(f.progress.traveled_m));
    setKv("prog_tgt", f.progress.to_target_m != null ? fmtDist(f.progress.to_target_m) : "—");

    const k = f.kalman, t = f.tercom, n = f.nav;
    r.kalman_box.hidden = !k;
    if (k) {
      const s = k.state, sg = k.sigma;
      setKv("kf_pos", `${nf(s.east_m, 0)} · ${nf(s.north_m, 0)} · ${nf(s.up_m, 0)}`);
      setKv("kf_vel", `${nf(s.vel_east_ms, 1)} · ${nf(s.vel_north_ms, 1)} · ${nf(s.vel_up_ms, 1)}`);
      setKv("kf_spos", `${nf(sg.pos_e_m, 2)} · ${nf(sg.pos_n_m, 2)} · ${nf(sg.pos_u_m, 2)} m`);
      setKv("kf_svel", `${nf(sg.vel_e_ms, 3)} · ${nf(sg.vel_n_ms, 3)} · ${nf(sg.vel_u_ms, 3)} m/s`);
      setKv("kf_sh", `${nf(k.pos_sigma_h_m, 2)} m`, k.pos_sigma_h_m > 30 ? "warn" : "ok");
      setKv("kf_s3d", `${nf(k.pos_sigma_3d_m, 2)} m`);
      setKv("kf_sv3d", `${nf(k.vel_sigma_3d_ms, 3)} m/s`);
      setKv("kf_q", nf(k.process_noise_std, 3));
    }
    r.tercom_box.hidden = !t;
    if (t) {
      setBar("tc_corr", t.correlation ?? 0, t.match ? "ok" : "");
      setKv("tc_status", t.active ? "FIX ACCEPTED" : (t.suitable ? "SEARCHING" : "TERRAIN TOO FLAT"), t.active ? "ok" : (t.suitable ? "" : "warn"));
      setKv("tc_match", t.match ? "yes" : "no", t.match ? "ok" : "");
      setKv("tc_rough", `${nf(t.roughness_m, 1)} m σ`, t.suitable ? "ok" : "warn");
      setKv("tc_thresh", `${nf(t.threshold_m, 1)} m σ`);
      setKv("tc_fixes", `${nf(t.fixes)}`);
      setKv("tc_win", t.search_size ? `${nf(t.search_size)} px` : "—");
      setKv("tc_acc", t.lateral_acc_m != null ? `±${nf(t.lateral_acc_m, 1)} m` : "—");
      setKv("tc_rate", t.period_s ? `${nf(1 / t.period_s, 1)} Hz` : "—");
      setKv("tc_pos", (t.matched_lat != null && t.matched_lon != null) ? `${fmtLat(t.matched_lat)} ${fmtLon(t.matched_lon)}` : "—");
    }
    r.nav_box.hidden = !n;
    if (n) {
      setKv("nav_gps_hz", `${nf(1 / n.gps_period_s, 0)} Hz`);
      setKv("nav_gps_fix", `${nf(n.gps_fixes)}`);
      setKv("nav_ins_hz", `${nf(1 / n.ins_period_s, 0)} Hz`);
      setKv("nav_ins_dist", n.ins_distance_m != null ? fmtDist(n.ins_distance_m) : "—");
    }
    r.nav_note.hidden = !!(k || t || n);

    // Controls values
    const c = f.ctrl;
    const ctrlPhase = c?.phase || f.stage;
    const defaultLaw = {
      BOOST: "Boost Pitch-Over + Pure Pursuit",
      CRUISE: "L1 Path Follower + AutoPilot",
      TERMINAL: "Impact-Angle Optimal + PN",
    }[ctrlPhase] || "—";
    const phaseTone = ctrlPhase === "TERMINAL" ? "warn" : ctrlPhase === "CRUISE" ? "ok" : "";

    setKv("g_stage", f.stage, f.stage === "TERMINAL" ? "warn" : f.stage === "CRUISE" ? "ok" : "");
    setKv("g_law", c?.guidance_law || defaultLaw, phaseTone);
    setKv("g_yaw", `${nf(f.att.yaw, 1)}°`);
    setKv("g_fpa", `${nf(f.att.fpa, 2)}°`);
    setKv("g_pitch", `${nf(f.att.pitch, 2)}°`);
    setKv("g_roll", `${nf(f.att.roll, 2)}°`);

    const isBoost = !!c && ctrlPhase === "BOOST";
    r.ctrl_boost_box.hidden = !isBoost;
    r.ctrl_cmd_box.hidden = !c || isBoost;
    r.ctrl_note.hidden = !!c;
    if (isBoost) {
      setKv("c_boost_prop", "Solid Booster · Full Thrust (TVC)");
    } else if (c) {
      setBar("c_thr", c.throttle ?? 0);
      setBar("c_turn", c.accel_turn ?? 0);
      setBar("c_climb", c.accel_climb ?? 0);
      r.c_talt_row.hidden = c.target_alt == null;
      r.c_tspd_row.hidden = c.target_spd == null;
      r.c_vscmd_row.hidden = c.vs_cmd == null;
      if (c.target_alt != null) setKv("c_talt", `${nf(c.target_alt)} m`);
      if (c.target_spd != null) setKv("c_tspd", `${nf(c.target_spd)} m/s`);
      if (c.vs_cmd != null) setKv("c_vscmd", `${nf(c.vs_cmd, 1)} m/s`);
    }
    setKv("v_e", `${nf(f.vel.east, 1)} m/s`);
    setKv("v_n", `${nf(f.vel.north, 1)} m/s`);
    setKv("v_u", `${nf(f.vel.up, 1)} m/s`, f.vel.up < -5 ? "warn" : "");
    setKv("v_gs", `${nf(f.vel.ground_speed, 1)} m/s`);

    // Phase-correlated active PIDs (switches automatically BOOST -> CRUISE -> TERMINAL)
    let activePids = Array.isArray(c?.pids) ? c.pids : [];
    if (!activePids.length && c) {
      if (c.alt_pid) activePids.push({ id: "cruise_vs", name: "Cruise Altitude PID", subtitle: "Vertical-Speed Hold", unit: "m/s²", err_unit: "m/s", ...c.alt_pid });
      if (c.spd_pid) activePids.push({ id: "cruise_spd", name: "Cruise Speed PID", subtitle: "Throttle Hold", unit: "", err_unit: "m/s", ...c.spd_pid });
    }
    r.pid_head.hidden = activePids.length === 0;
    if (activePids.length > 0) {
      r.pid_phase_badge.textContent = ctrlPhase;
      r.pid_phase_badge.dataset.stage = ctrlPhase;
    }
    const activeIds = new Set();
    for (let i = 0; i < activePids.length; i++) {
      const p = activePids[i];
      const id = p.id || `${ctrlPhase}_${i}`;
      activeIds.add(id);
      const title = p.subtitle ? `${p.name} · ${p.subtitle}` : (p.name || id);
      const box = this._ensurePidBox(id, title);
      box.el.hidden = false;
      if (box.titleEl.textContent !== title) box.titleEl.textContent = title;
      const u = p.unit ? ` ${p.unit}` : "";
      const eu = p.err_unit ? ` ${p.err_unit}` : "";
      box.metaEl.textContent = `${nf(p.out, 3)}${u}`;
      const prefix = box.prefix;
      setKv(`${prefix}_gains`, `${nf(p.kp, 3)} · ${nf(p.ki, 3)} · ${nf(p.kd, 3)}`);
      setBar(`${prefix}_p`, p.p, "", p.out_min, p.out_max);
      setBar(`${prefix}_i`, p.i, "warn", p.out_min, p.out_max);
      setBar(`${prefix}_d`, p.d, "", p.out_min, p.out_max);
      setBar(`${prefix}_out`, p.out, "ok", p.out_min, p.out_max);
      setKv(`${prefix}_err`, `${nf(p.error, 3)}${eu}`);
      setKv(`${prefix}_int`, nf(p.integral, 3));
      setKv(`${prefix}_lim`, `${nf(p.out_min, 2)} … ${nf(p.out_max, 2)}${u}`);
    }
    for (const [id, box] of this._pidBoxes) {
      if (!activeIds.has(id)) box.el.hidden = true;
    }

    // Weather values
    const w = this.wind || (this.app.store.plan && this.app.store.plan.config);
    r.w_wind_box.hidden = !w;
    r.w_note.hidden = !!w;
    if (w) {
      setKv("w_spd", `${nf(w.wind_speed_ref_ms, 1)} m/s`);
      setKv("w_dir", w.wind_from_deg === "" || w.wind_from_deg == null ? "auto crosswind" : `${nf(w.wind_from_deg)}°`);
      setKv("w_turb", "Dryden gusts");
    }
    setKv("w_alt", `${nf(f.true.alt)} m`);
    setKv("w_agl", f.true.agl != null ? `${nf(f.true.agl)} m` : "—");
    setKv("w_gnd", f.true.ground_alt != null ? `${nf(f.true.ground_alt)} m` : "—");
  }

  // --- Transport & Topbar Actions -------------------------------------------
  _refreshActions() {
    const hasPlan = !!this.app.store.plan;

    // 1-click Split | 3D Focus | Map Focus stage switcher
    this.layoutSeg = el("div", { class: "seg", title: "Stage viewport layout" }, [
      ["split", "Split"], ["3d", "3D Focus"], ["map", "Map Focus"],
    ].map(([id, label]) => {
      const b = el("button", {
        type: "button", class: "seg__btn", dataset: { layout: id },
        "aria-selected": String(this.stageLayout === id), text: label,
        onClick: () => this._setStageLayout(id),
      });
      return b;
    }));

    this.playBtn = el("button", {
      class: "btn btn--primary btn--sm mission-run-btn", disabled: !hasPlan,
      onClick: () => this._onMainButton(),
    }, [el("span", { class: "mi" }), el("span", {})]);
    this._applyMainButton();

    const newBtn = el("button", {
      class: "btn btn--sm btn--ghost", title: "Plan a new route",
      onClick: () => this.app.navigateTo("planning"),
    }, [el("span", { class: "mi", text: "route" }), el("span", { text: "New mission" })]);

    this.speedSeg = el("div", { class: "seg", title: "Live speed — applies at launch (1× = real time)" },
      SPEEDS.map((s) => el("button", {
        type: "button", class: "seg__btn", "aria-selected": String(s === this.viewFactor), text: `${s}×`,
        onClick: (e) => {
          this.viewFactor = s;
          Array.from(this.speedSeg.children).forEach((b) => b.setAttribute("aria-selected", String(b === e.currentTarget)));
        },
      })));

    const speed = el("div", { class: "mission-speed" }, [
      el("span", { class: "mission-speed__label", text: "Speed" }), this.speedSeg,
    ]);
    this.app.setActions([this.layoutSeg, newBtn, speed, this.playBtn]);
  }

  _applyMainButton() {
    if (!this.playBtn) return;
    const mi = this.playBtn.querySelector(".mi");
    const label = this.playBtn.querySelector("span:last-child");
    const spec = {
      empty:   ["play_arrow", "Launch",   false],
      ready:   ["play_arrow", "Launch",   false],
      running: ["stop",       "Abort",    true],
      done:    ["replay",     "Relaunch", false],
    }[this.runState] || ["play_arrow", "Launch", false];
    mi.textContent = spec[0];
    label.textContent = spec[1];
    this.playBtn.classList.toggle("btn--danger", spec[2]);
    this.playBtn.classList.toggle("btn--primary", !spec[2]);
    this.playBtn.disabled = !this.app.store.plan;
  }

  _onMainButton() {
    if (!this.app.store.plan) return;
    if (this.runState === "running") this._abortRun();
    else this._launchLive();
  }

  _prepareLive(plan) {
    this.live?.stop(); this.live = null; this._planning = false;
    this.player?.destroy();
    this.wind = plan.config;
    this._setupScene({
      startGps: plan.start_gps, targetGps: plan.target_gps,
      demName: plan.dem_name, demGrid: plan.dem_grid, trajectory: plan.trajectory,
    });
    this._setPlayer(new Player([], "live"));
    this.banner?.reset();
    this.runState = "ready";
    this._applyMainButton();
    this._updateMonitorEmpty();
    this.map.setInfo("<b>Route armed</b> — press Launch to fly");
  }

  async _setupScene({ startGps, targetGps, demName, demGrid, trajectory }) {
    let grid = demGrid;
    if (!grid && demName) { try { grid = await api.demGrid(demName, 220); } catch { /* ignore */ } }
    if (grid) { this.map.setDEM(grid); this.viewer.setDEM(grid); }
    this.viewer.setStart(startGps); this.map.setStart(startGps);
    if (targetGps) { this.viewer.setTarget(targetGps); this.map.setTarget(targetGps); }
    this.map.setPlan(trajectory); this.viewer.setPlan(trajectory);
    const pullup = this._planPullup(this.app.store.plan, trajectory, targetGps);
    this.map.setPullup(pullup); this.viewer.setPullup(pullup);
    this.map.resetPath(); this.viewer.resetPath();
    this.viewer.resetView();
    this._fitMap();
  }

  _planPullup(plan, trajectory, targetGps) {
    if (!plan) return null;
    if (plan.pullup_gps) return plan.pullup_gps;
    const b = plan.profile?.basic;
    if (!b || !trajectory || !targetGps) return null;
    return terminalPullupGps(b.cruise_speed, b.max_g_force, plan.config?.impact_angle_deg, trajectory, targetGps);
  }

  _setPlayer(player) {
    this.player = player;
    Object.values(this.charts).forEach((c) => c.reset());
    player.onFrame((f, i) => this._renderFrame(f, i));
  }

  _fitMap() {
    const traj = this.app.store.plan?.trajectory;
    if (traj?.length) return this.map.fitPoints(traj.map((p) => [p[0], p[1]]));
    const g = this.map.grid; if (g) this.map.fit(g.bounds);
  }

  // --- Live WebSocket Stream ------------------------------------------------
  _launchLive() {
    const plan = this.app.store.plan;
    if (!plan) return;
    this.map.resetPath(); this.viewer.resetPath();
    Object.values(this.charts).forEach((c) => c.reset());
    this.banner?.reset();
    this.player?.destroy();
    this.player = new Player([], "live");
    this._setPlayer(this.player);
    this.runState = "running";
    this._planning = true;
    this._applyMainButton();
    toast(plan.trajectory?.length ? "Launching — flying planned route…" : "Planning route…");
    this.live = connectLive(
      {
        profile: plan.profile_name,
        config: {
          ...plan.config,
          dem_name: plan.dem_name,
          start_gps: plan.start_gps,
          target_gps: plan.target_gps,
          trajectory: plan.trajectory,
          view_factor: this.viewFactor,
        },
      },
      {
        onMessage: (msg) => this._onLiveMessage(msg),
        onError: () => toast("Live simulation error", "err"),
        onClose: () => {
          this.live = null; this._planning = false;
          if (this.runState === "running") { this.runState = "done"; this._applyMainButton(); }
        },
      });
  }

  _abortRun() {
    this.live?.stop(); this.live = null; this._planning = false;
    this.map.resetPath(); this.viewer.resetPath();
    Object.values(this.charts).forEach((c) => c.reset());
    this.banner?.reset();
    this.player?.destroy();
    this._setPlayer(new Player([], "live"));
    this.runState = "ready";
    this._applyMainButton();
    this._updateMonitorEmpty();
    this.map.setInfo("<b>Mission aborted</b> — press Launch to fly again");
    toast("Mission aborted — ready to relaunch", "warn");
  }

  _onLiveMessage(msg) {
    if (msg.type === "frame") {
      if (this._planning) { this._planning = false; toast("Route ready — flying", "ok"); }
      this.player.append(msg.frame);
    } else if (msg.type === "log") {
      if (/^\[(plan|launch|abort|done)\]/.test(msg.line || "")) toast(msg.line);
    } else if (msg.type === "result") {
      this.app.store.mission = { id: "live", frames: this.player.frames, result: msg.result };
      toast(`Simulation complete — ${msg.result.outcome}`, "ok");
    } else if (msg.type === "error") {
      toast(msg.message, "err");
    }
  }

  // --- Per-Frame Render -----------------------------------------------------
  _renderFrame(frame) {
    if (!frame) return;
    this.banner?.update(frame);
    this.pfd?.update(frame);

    this.map.pushPath(frame.true.lat, frame.true.lon, frame.stage);
    this.viewer.pushFrame(frame);
    this.map.setMissile({ lat: frame.true.lat, lon: frame.true.lon, yaw: frame.att.yaw, label: this.missileLabel, stage: frame.stage });

    this.charts.pos.push(frame.err.pos_m);
    this.charts.alt.push(frame.err.alt_m);
    this.charts.agl.push(frame.true.agl ?? 0);
    this.charts.spd.push(frame.vel.ground_speed);

    const mach = (frame.vel.ground_speed || 0) / 340.3;
    this.map.setInfo(`ALT <b>${nf(frame.true.alt)}</b> m · SPD <b>${nf(frame.vel.ground_speed)}</b> m/s`);
    this.viewHud.innerHTML =
      `HDG <b>${nf(frame.att.yaw)}</b>° · FPA <b>${nf(frame.att.fpa, 1)}</b>° · M<b>${mach.toFixed(2)}</b><br>` +
      `ALT <b>${nf(frame.true.alt)}</b> m · AGL <b>${frame.true.agl != null ? nf(frame.true.agl) : "—"}</b> m`;

    // Coalesce monitor text/bar patching to rAF — ALWAYS live even while hovering!
    this._monFrame = frame;
    if (this._monRaf == null) {
      this._monRaf = requestAnimationFrame(() => {
        this._monRaf = null;
        if (this._monFrame) this._patchMonitor(this._monFrame);
      });
    }
  }
}

// --- helpers ----------------------------------------------------------------
function icon(name, title, onClick) {
  return el("button", { type: "button", class: "instr__btn", title, "aria-label": title, onClick }, [el("span", { class: "mi", text: name })]);
}
function viewToggle(label, checked, onChange) {
  const input = el("input", { type: "checkbox", checked, onChange: (e) => onChange(e.target.checked) });
  return el("label", { class: "map-menu__row" }, [input, el("span", { text: label })]);
}
function leg(colorVar, label, dashed) {
  return el("span", {}, [el("i", { style: { color: `var(${colorVar})`, borderTopStyle: dashed ? "dashed" : "solid" } }), el("span", { text: label })]);
}
function sectionTitle(t) { return el("div", { class: "label", style: { margin: "12px 0 6px" }, text: t }); }
function subLabel(t) { return el("div", { class: "mon-sublabel", text: t }); }
function clamp01(v) { return Math.max(0, Math.min(1, v)); }
