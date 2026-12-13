// Draggable IDE-style splitters (col-resize / row-resize) with localStorage
// persistence, double-click reset to default, and smooth live resize callbacks.

import { el, clamp } from "./util.js";

const STORAGE_PREFIX = "gnc-split:";

/**
 * Create a draggable splitter divider bound to a CSS custom property.
 *
 * @param {object} opts
 * @param {"vertical"|"horizontal"} opts.orientation - vertical divides left|right; horizontal divides top/bottom
 * @param {HTMLElement} opts.target - element receiving `style.setProperty(cssVar, ...)`
 * @param {string} opts.cssVar - CSS custom property name, e.g. "--plan-inspector-w"
 * @param {string} opts.storageKey - unique persistence key
 * @param {number} opts.defaultVal - default numeric value in `unit`
 * @param {"px"|"%"} [opts.unit="px"] - unit for CSS value
 * @param {number} opts.min - minimum numeric value in `unit`
 * @param {number|(()=>number)} opts.max - maximum numeric value in `unit`
 * @param {boolean} [opts.invert=false] - true when dragging +X/+Y shrinks the sized pane (right/bottom panes)
 * @param {HTMLElement} [opts.measureEl] - container used as 100% reference for "%" units (defaults to target)
 * @param {()=>void} [opts.onResize] - invoked during & after drag (e.g. map/viewer invalidate)
 * @param {string} [opts.label] - accessible aria-label
 */
export function createSplitter(opts) {
  const {
    orientation,
    target,
    cssVar,
    storageKey,
    defaultVal,
    unit = "px",
    min,
    max,
    invert = false,
    measureEl = target,
    onResize = null,
    label = "Resize panels",
  } = opts;

  const isVert = orientation === "vertical";
  const fullKey = STORAGE_PREFIX + storageKey;
  const resolveMax = () => (typeof max === "function" ? max() : max);

  let currentVal = defaultVal;
  try {
    const saved = localStorage.getItem(fullKey);
    if (saved != null) {
      const n = Number(saved);
      if (Number.isFinite(n)) currentVal = clamp(n, min, resolveMax());
    }
  } catch { /* ignore storage errors */ }

  const apply = (val, persist = false) => {
    const clamped = clamp(val, min, Math.max(min, resolveMax()));
    currentVal = clamped;
    const formatted = unit === "%" ? `${clamped.toFixed(2)}%` : `${Math.round(clamped)}px`;
    target.style.setProperty(cssVar, formatted);
    if (persist) {
      try { localStorage.setItem(fullKey, String(Number(clamped.toFixed(2)))); } catch { /* ignore */ }
    }
    onResize?.();
  };

  // Apply initial/restored size immediately
  apply(currentVal, false);

  const node = el("div", {
    class: `splitter splitter--${orientation}`,
    role: "separator",
    tabindex: "0",
    "aria-orientation": orientation,
    "aria-label": label,
    title: "Drag to resize · Double-click to reset",
  });

  let dragging = false;
  let startCoord = 0;
  let startVal = currentVal;

  const onDown = (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    e.preventDefault();
    dragging = true;
    startCoord = isVert ? e.clientX : e.clientY;
    startVal = currentVal;
    node.classList.add("is-dragging");
    document.body.classList.add(isVert ? "is-resizing-col" : "is-resizing-row");
    node.setPointerCapture(e.pointerId);
  };

  const onMove = (e) => {
    if (!dragging) return;
    const coord = isVert ? e.clientX : e.clientY;
    let deltaPx = (coord - startCoord) * (invert ? -1 : 1);
    let nextVal;
    if (unit === "%") {
      const rect = measureEl.getBoundingClientRect();
      const span = Math.max(1, isVert ? rect.width : rect.height);
      nextVal = startVal + (deltaPx / span) * 100;
    } else {
      nextVal = startVal + deltaPx;
    }
    apply(nextVal, false);
  };

  const onUp = (e) => {
    if (!dragging) return;
    dragging = false;
    node.classList.remove("is-dragging");
    document.body.classList.remove("is-resizing-col", "is-resizing-row");
    if (e.pointerId != null && node.hasPointerCapture(e.pointerId)) {
      node.releasePointerCapture(e.pointerId);
    }
    apply(currentVal, true);
  };

  node.addEventListener("pointerdown", onDown);
  node.addEventListener("pointermove", onMove);
  node.addEventListener("pointerup", onUp);
  node.addEventListener("pointercancel", onUp);
  node.addEventListener("lostpointercapture", onUp);

  // Double-click resets cleanly to default ratio
  node.addEventListener("dblclick", () => {
    apply(defaultVal, true);
  });

  // Keyboard accessibility: arrow keys adjust by step, Home resets
  node.addEventListener("keydown", (e) => {
    const step = unit === "%" ? 2 : 16;
    const decKey = isVert ? "ArrowLeft" : "ArrowUp";
    const incKey = isVert ? "ArrowRight" : "ArrowDown";
    if (e.key === decKey) { e.preventDefault(); apply(currentVal + (invert ? step : -step), true); }
    else if (e.key === incKey) { e.preventDefault(); apply(currentVal + (invert ? -step : step), true); }
    else if (e.key === "Home") { e.preventDefault(); apply(defaultVal, true); }
  });

  return node;
}
