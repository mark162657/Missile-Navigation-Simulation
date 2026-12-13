// Thin client over the backend JSON/WebSocket API with client-side DEM grid caching
// and AbortSignal support so rapid DEM switching never races or stutters.

async function getJSON(url, signal) {
  const r = await fetch(url, { signal });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const b = await r.json(); if (b.detail) msg = b.detail; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}

async function postJSON(url, body, signal) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const b = await r.json(); if (b.detail) msg = b.detail; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}

const _demGridCache = new Map();
const _demGridInflight = new Map();

async function demGrid(name, maxSize = 180, signal = undefined) {
  const key = `${name}:${maxSize}`;
  if (_demGridCache.has(key)) return _demGridCache.get(key);

  // Deduplicate concurrent fetches for the exact same tile when no per-caller abort is needed,
  // or run a dedicated abortable fetch when signal is supplied.
  if (!signal && _demGridInflight.has(key)) return _demGridInflight.get(key);

  const url = `/api/dems/${encodeURIComponent(name)}/grid?max_size=${maxSize}`;
  const req = getJSON(url, signal).then((grid) => {
    if (_demGridCache.size >= 12) _demGridCache.delete(_demGridCache.keys().next().value);
    _demGridCache.set(key, grid);
    return grid;
  });

  if (!signal) {
    _demGridInflight.set(key, req);
    req.finally(() => _demGridInflight.delete(key));
  }
  return req;
}

export const api = {
  dems: () => getJSON("/api/dems"),
  demGrid,
  demElevation: (name, lat, lon, signal) =>
    getJSON(`/api/dems/${encodeURIComponent(name)}/elevation?lat=${lat}&lon=${lon}`, signal),
  engines: () => getJSON("/api/engines"),
  profiles: () => getJSON("/api/profiles"),
  saveProfile: (p) => postJSON("/api/profiles", p),
  missions: () => getJSON("/api/missions"),
  mission: (id) => getJSON(`/api/missions/${encodeURIComponent(id)}`),
  results: () => getJSON("/api/results"),
  plan: (req, signal) => postJSON("/api/plan", req, signal),
};

// Live simulation over WebSocket. Returns a controller with .stop().
export function connectLive(spec, handlers = {}) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  let closed = false;

  ws.addEventListener("open", () => ws.send(JSON.stringify(spec)));
  ws.addEventListener("message", (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    handlers.onMessage && handlers.onMessage(msg);
  });
  ws.addEventListener("error", () => handlers.onError && handlers.onError(new Error("WebSocket error")));
  ws.addEventListener("close", () => { if (!closed) { closed = true; handlers.onClose && handlers.onClose(); } });

  return {
    stop() {
      closed = true;
      try { ws.send("stop"); } catch { /* ignore */ }
      try { ws.close(); } catch { /* ignore */ }
    },
    get ready() { return ws.readyState === WebSocket.OPEN; },
  };
}
