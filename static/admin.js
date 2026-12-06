// Fraud & Moderation dashboard (api/admin.py). Seller content is put on the page only as text, through
// h() below, never as HTML: a listing's title cannot run script in the reviewer's browser.
"use strict";

const STATUS = { allowed: "#0aac23", suspicious: "#fbb315", blocked: "#dc3c3d", escalated: "#7f1d1d" };
const LEVEL = {
  low: { name: "Low", color: "#0aac23" },
  medium: { name: "Medium", color: "#fbb315" },
  high: { name: "High", color: "#f18a59" },
  critical: { name: "Critical", color: "#dc3c3d" },
};
const TIER = {
  trusted: { name: "Trusted", cls: "low" },
  watch: { name: "Watch", cls: "medium" },
  high_risk: { name: "High risk", cls: "high" },
  critical: { name: "Critical", cls: "critical" },
};
const OUTCOME = {
  allowed: "Allowed",
  suspicious: "Suspicious",
  blocked: "Refused",
  escalated: "Safety alert",
};
const ROLE = { product: "Product", logo: "Shop logo", cover: "Shop cover", profile: "Shop name & words" };
const INK = "#334155";
const GRID = "#eef2f6";

const state = {
  page: "overview",
  days: 14,
  filters: { outcome: "", role: "", min_risk: "", q: "", seller: "", sellerName: "" },
  cases: [],
  charts: {},
  report: null,
  drawerOpen: false,
  policy: "binary",
};

/* ── helpers ─────────────────────────────────────────────────────────── */

/** Build an element. Children that are strings become text nodes. */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.setAttribute("style", v);
    else if (k.startsWith("on")) { el[k] = v; (el.__on ||= []).push(k); }
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

/**
 * Live refreshes patch what is on screen instead of rebuilding it: a node that did not change is left
 * alone, a changed text is rewritten in place, only rows that are new or gone are added or removed.
 * Nothing blinks, scroll and focus stay where they were, and an open <details> stays open.
 */
function morphNode(old, nw) {
  if (old.nodeType !== nw.nodeType || old.nodeName !== nw.nodeName) { old.replaceWith(nw); return; }
  if (old.nodeType === Node.TEXT_NODE) { if (old.data !== nw.data) old.data = nw.data; return; }
  if (old.nodeType !== Node.ELEMENT_NODE) return;
  if (old.nodeName === "CANVAS") return; // a chart draws on it; drawChart updates it in place
  for (const a of [...old.attributes]) if (!nw.hasAttribute(a.name) && !(a.name === "open" && old.nodeName === "DETAILS")) old.removeAttribute(a.name);
  for (const a of nw.attributes) if (old.getAttribute(a.name) !== a.value) old.setAttribute(a.name, a.value);
  for (const k of old.__on || []) old[k] = null;
  for (const k of nw.__on || []) old[k] = nw[k];
  old.__on = nw.__on;
  if ((old.nodeName === "INPUT" || old.nodeName === "TEXTAREA" || old.nodeName === "SELECT") && old === document.activeElement) return;
  if (old.nodeName === "OPTION") old.selected = nw.selected;
  morphChildren(old, [...nw.childNodes]);
}
function morphChildren(el, nodes) {
  const olds = [...el.childNodes];
  const keyed = nodes.length > 0 && nodes.every((n) => n.nodeType === Node.ELEMENT_NODE && n.dataset.key);
  if (!keyed) {
    nodes.forEach((n, i) => { if (olds[i]) morphNode(olds[i], n); else el.append(n); });
    for (const o of olds.slice(nodes.length)) o.remove();
    return;
  }
  // Rows with a key (a case, an alert): a new one is inserted where it belongs, the others stay put.
  const byKey = new Map(olds.filter((o) => o.nodeType === Node.ELEMENT_NODE && o.dataset.key).map((o) => [o.dataset.key, o]));
  let at = el.firstChild;
  for (const n of nodes) {
    const o = byKey.get(n.dataset.key);
    if (o) { byKey.delete(n.dataset.key); if (o !== at) el.insertBefore(o, at); morphNode(o, n); at = o.nextSibling; }
    else el.insertBefore(n, at);
  }
  while (at) { const next = at.nextSibling; at.remove(); at = next; }
}
/** Like replaceChildren, without the flash. */
Element.prototype.patch = function patch(...children) {
  morphChildren(this, children.flat().filter((c) => c !== null && c !== undefined && c !== false).map((c) => (c instanceof Node ? c : document.createTextNode(String(c)))));
};
/** An inline icon from a fixed set (no seller text ever reaches this). */
function icon(name) {
  const paths = {
    check: "M5 12.5l4.5 4.5L19 7.5",
    alert: "M12 4l9 16H3zM12 10v4M12 17.5v.01",
    x: "M6 6l12 12M18 6 6 18",
    shield: "M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6zM12 8v5M12 16v.01",
    list: "M4 6h16M4 12h16M4 18h10",
    gauge: "M12 14l4-4M4 18a9 9 0 1 1 16 0",
    clock: "M12 7v5l3 2M12 21a9 9 0 1 1 0-18 9 9 0 0 1 0 18z",
    shop: "M4 9l1.5-5h13L20 9M4 9v11h16V9M4 9h16",
  };
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", paths[name] || "");
  svg.append(p);
  return svg;
}
const OUTCOME_ICON = { allowed: "check", suspicious: "alert", blocked: "x", escalated: "shield" };

async function api(path, options = {}) {
  const res = await fetch(`/admin/api${path}`, {
    credentials: "same-origin",
    ...options,
    headers: { Accept: "application/json", ...(options.body ? { "Content-Type": "application/json", "X-Requested-With": "console" } : {}), ...(options.headers || {}) },
  });
  if (!res.ok) {
    let msg = `${res.status}`;
    try { msg = (await res.json()).detail || msg; } catch (_) { /* not json */ }
    throw new Error(msg);
  }
  return res.json();
}

const money = (n) => (n === null || n === undefined || n === "" ? "—" : `TZS ${Math.round(Number(n)).toLocaleString("en")}`);
const pct = (x) => (typeof x === "number" ? `${Math.round(x * 100)}%` : "—");
const num = (n) => (n === null || n === undefined ? "—" : Number(n).toLocaleString("en"));
const share = (n, total) => (total ? `${Math.round((100 * n) / total)}%` : "0%");
const levelOf = (risk) => (risk >= 85 ? "critical" : risk >= 60 ? "high" : risk >= 30 ? "medium" : "low");
function ago(iso) {
  if (!iso) return "";
  const s = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  if (s < 7 * 86400) return `${Math.floor(s / 86400)} d ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}
const when = (iso) => (iso ? new Date(iso).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "");
const isoDay = (d) => d.toISOString().slice(0, 10);

function outcomeTag(outcome) {
  return h("span", { class: `outcome outcome--${outcome}` }, icon(OUTCOME_ICON[outcome]), OUTCOME[outcome] || outcome);
}
function lvlTag(level, text) {
  return h("span", { class: `lvl lvl--${level}` }, text || (LEVEL[level] || {}).name || level);
}
function scoreRing(risk, large = false) {
  const level = levelOf(risk);
  return h("span", { class: `score${large ? " score--lg" : ""}`, style: `--v:${risk};--c:${LEVEL[level].color}`, title: `Risk ${risk}/100 · ${LEVEL[level].name}`, role: "img", "aria-label": `Risk ${risk} of 100, ${LEVEL[level].name}` }, h("b", {}, risk));
}
function mainFinding(c) {
  const f = (c.findings || [])[0];
  if (c.outcome === "escalated") return "Child-safety signal";
  return f ? f.label : c.outcome === "allowed" ? "Nothing found" : "—";
}

/* ── engine status ───────────────────────────────────────────────────── */

async function loadSummary() {
  const s = await api("/summary");
  // A page newer than the server behind it (the server was not restarted): say so, plainly.
  document.getElementById("stale-warning").hidden = "policy" in s;
  state.policy = s.policy || "binary";
  const models = Object.values(s.models || {});
  const off = models.filter((m) => m.status === "unavailable").length;
  document.getElementById("engine-status").patch(
    h("div", { class: off ? "engine__row engine__row--bad" : "engine__row" }, off ? `${off} model(s) unavailable` : `${models.filter((m) => m.status === "ready").length} models ready · ${s.device}`),
    h("div", { class: s.csam_hash_matching === "configured" ? "engine__row" : "engine__row engine__row--warn" }, `Known-abuse hashes ${s.csam_hash_matching === "configured" ? "on" : "off"}`),
    h("div", { class: "engine__row" }, `Policy: ${state.policy === "binary" ? "allow or refuse" : "with human review"}`),
  );
}

/* ── charts ──────────────────────────────────────────────────────────── */

function chartDefaults() {
  if (!window.Chart) return;
  Chart.defaults.font.family = getComputedStyle(document.documentElement).fontFamily;
  Chart.defaults.font.size = 12;
  Chart.defaults.color = INK;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.pointStyle = "rectRounded";
  Chart.defaults.plugins.legend.labels.boxWidth = 10;
  Chart.defaults.plugins.tooltip.backgroundColor = "#0f172a";
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 8;
  Chart.defaults.plugins.tooltip.boxPadding = 4;
}

function drawChart(key, canvas, config) {
  if (!window.Chart || !canvas) return null;
  const old = state.charts[key];
  // The same chart on the same canvas: new figures go into it in place, without a redraw from scratch.
  if (old && old.canvas === canvas && canvas.isConnected && old.config.type === config.type && old.data.datasets.length === config.data.datasets.length) {
    old.data.labels = config.data.labels;
    old.data.datasets.forEach((d, i) => Object.assign(d, config.data.datasets[i]));
    old.options = config.options; // callbacks that read the new figures (tooltips)
    old.update("none");
    return old;
  }
  if (old) old.destroy();
  state.charts[key] = new Chart(canvas, config);
  return state.charts[key];
}

function dailyConfig(series, opts = {}) {
  const label = (d) => new Date(`${d}T00:00:00`).toLocaleDateString(undefined, { day: "numeric", month: "short" });
  const set = (name, key, color) => ({
    label: name, data: series.map((s) => s[key]), backgroundColor: color,
    borderColor: "#ffffff", borderWidth: { top: 2 }, borderRadius: 4, borderSkipped: "bottom", maxBarThickness: 36,
  });
  return {
    type: "bar",
    data: {
      labels: series.map((s) => label(s.day)),
      datasets: [set("Allowed", "allowed", STATUS.allowed), set("Suspicious", "suspicious", STATUS.suspicious), set("Refused", "blocked", STATUS.blocked)],
    },
    options: {
      maintainAspectRatio: false,
      animation: opts.animation ?? { duration: 300 },
      devicePixelRatio: opts.dpr,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "top", align: "end" },
        tooltip: { callbacks: { footer: (items) => `Total ${items.reduce((n, i) => n + i.parsed.y, 0)}` } },
      },
      scales: {
        x: { stacked: true, grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 10 } },
        y: { stacked: true, beginAtZero: true, grid: { color: GRID }, border: { display: false }, ticks: { precision: 0 } },
      },
    },
  };
}

function reasonsConfig(rows, color, noun, opts = {}) {
  return {
    type: "bar",
    data: {
      labels: rows.map((r) => r.label),
      datasets: [{ label: noun, data: rows.map((r) => r.count), backgroundColor: color, borderRadius: 4, borderSkipped: "start", maxBarThickness: 22 }],
    },
    options: {
      indexAxis: "y",
      maintainAspectRatio: false,
      animation: opts.animation ?? { duration: 300 },
      devicePixelRatio: opts.dpr,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => ` ${i.parsed.x} ${noun}` } } },
      scales: {
        x: { beginAtZero: true, grid: { color: GRID }, border: { display: false }, ticks: { precision: 0 } },
        y: { grid: { display: false }, ticks: { autoSkip: false, callback(v) { const t = this.getLabelForValue(v); return t.length > 34 ? `${t.slice(0, 33)}…` : t; } } },
      },
    },
  };
}

/* ── overview ────────────────────────────────────────────────────────── */

function kpi(cls, label, value, note, iconName) {
  return h("div", { class: `kpi kpi--${cls}` },
    h("div", { class: "kpi__label" }, iconName ? icon(iconName) : null, label),
    h("div", { class: "kpi__value" }, value),
    h("div", { class: "kpi__note" }, note));
}

async function loadOverview() {
  const a = await api(`/analytics?days=${state.days}`);
  const t = a.totals;
  document.getElementById("kpis").patch(
    kpi("neutral", "Uploads checked", num(t.checks), `${num(t.sellers)} shops · ${periodName()}`, "list"),
    kpi("allowed", "Allowed clean", num(t.allowed), `${share(t.allowed, t.checks)} went live, nothing found`, "check"),
    kpi("suspicious", "Allowed, suspicious", num(t.suspicious), `${t.suspicious_rate}% live but marked`, "alert"),
    kpi("blocked", "Refused", num(t.blocked + t.escalated), `${t.block_rate}% never published${t.escalated ? ` · ${t.escalated} safety` : ""}`, "x"),
    kpi("neutral", "Average risk", `${t.avg_risk}`, "out of 100, every upload", "gauge"),
    kpi("neutral", "Check time", t.avg_ms === null ? "—" : `${(t.avg_ms / 1000).toFixed(1)} s`, "average per upload", "clock"),
  );

  drawChart("daily", document.getElementById("chart-daily"), dailyConfig(a.series));

  const blockedEmpty = a.blocked_by.length === 0;
  document.getElementById("blocked-empty").hidden = !blockedEmpty;
  document.getElementById("chart-blocked").parentElement.hidden = blockedEmpty;
  if (!blockedEmpty) drawChart("blocked", document.getElementById("chart-blocked"), reasonsConfig(a.blocked_by.slice(0, 8), STATUS.blocked, "refused"));
  const fi = a.found_in || {};
  document.getElementById("found-in").textContent = blockedEmpty ? "" : `found in photos ${fi.photo || 0} · in text ${fi.text || 0}`;

  const flaggedEmpty = a.flagged_by.length === 0;
  document.getElementById("flagged-empty").hidden = !flaggedEmpty;
  document.getElementById("chart-flagged").parentElement.hidden = flaggedEmpty;
  if (!flaggedEmpty) drawChart("flagged", document.getElementById("chart-flagged"), reasonsConfig(a.flagged_by.slice(0, 8), STATUS.suspicious, "marked"));

  renderSpread(a.risk_levels, t.checks);
  renderTopSellers(a.sellers);
  await loadAlerts();
}

function renderSpread(levels, total) {
  const order = ["low", "medium", "high", "critical"];
  const bar = h("div", { class: "spread__bar", role: "img", "aria-label": order.map((k) => `${LEVEL[k].name} ${levels[k] || 0}`).join(", ") },
    order.filter((k) => levels[k]).map((k) => h("span", { style: `width:${(100 * levels[k]) / Math.max(1, total)}%;background:${LEVEL[k].color}`, title: `${LEVEL[k].name}: ${levels[k]}` })));
  const ranges = { low: "0–29", medium: "30–59", high: "60–84", critical: "85–100" };
  const notes = { low: "clean", medium: "minor finding", high: "suspicious", critical: "refused" };
  document.getElementById("risk-spread").patch(
    bar,
    ...order.map((k) => h("div", { class: "spread__row" },
      lvlTag(k),
      h("span", { class: "muted" }, `${ranges[k]} · ${notes[k]}`),
      h("span", {}, h("span", { class: "spread__n" }, num(levels[k] || 0)), h("span", { class: "spread__share" }, share(levels[k] || 0, total))))),
    h("div", { class: "spread__total" }, h("span", {}, "All uploads"), h("b", {}, num(total))),
  );
}

function renderTopSellers(list) {
  const box = document.getElementById("top-sellers");
  const risky = list.filter((s) => s.score > 0).slice(0, 6);
  if (!risky.length) { box.patch(h("p", { class: "panel__empty" }, "No risky shops in this period.")); return; }
  box.patch(h("div", { class: "mini" }, risky.map((s) => h("button", { type: "button", class: "mini__row", onclick: () => showSeller(s) },
    scoreRing(s.score),
    h("div", { style: "min-width:0" }, h("div", { class: "mini__title" }, s.seller_name || s.seller_id), h("div", { class: "mini__sub" }, s.explanation)),
    lvlTag(TIER[s.tier].cls, TIER[s.tier].name)))));
}

async function loadAlerts() {
  const [blocked, suspicious, esc] = await Promise.all([
    api("/cases?view=all&current=true&outcome=blocked&limit=8"), api("/cases?view=all&current=true&outcome=suspicious&limit=8"), api("/cases?view=all&current=true&outcome=escalated&limit=4"),
  ]);
  const list = [...esc.cases, ...blocked.cases, ...suspicious.cases].sort((x, y) => y.id - x.id).slice(0, 8);
  const box = document.getElementById("alerts");
  const n = list.filter((c) => Date.now() - Date.parse(c.created_at) < 86400000).length;
  const badge = document.getElementById("nav-alerts");
  badge.hidden = n === 0;
  badge.textContent = n;
  if (!list.length) { box.patch(h("p", { class: "panel__empty" }, "No refused or suspicious uploads yet.")); return; }
  box.patch(h("div", { class: "mini" }, list.map((c) => h("button", { type: "button", class: "mini__row", onclick: () => openCase(c.id) },
    scoreRing(c.risk_score),
    h("div", { style: "min-width:0" }, h("div", { class: "mini__title" }, c.title), h("div", { class: "mini__sub" }, `${mainFinding(c)} · ${c.seller_name || c.seller_id} · ${ago(c.created_at)}`)),
    outcomeTag(c.outcome)))));
}

/* ── activity ────────────────────────────────────────────────────────── */

async function loadCases(append = false) {
  // Checks a newer check of the same listing replaced are history: hidden here, kept in reports.
  const q = new URLSearchParams({ view: "all", limit: "60", current: "true" });
  for (const k of ["outcome", "role", "min_risk", "q", "seller"]) if (state.filters[k]) q.set(k, state.filters[k]);
  if (append && state.cases.length) q.set("before", String(state.cases[state.cases.length - 1].id));
  const body = document.getElementById("cases");
  try {
    const { cases } = await api(`/cases?${q}`);
    state.cases = append ? state.cases.concat(cases) : cases;
    renderCases();
    act.lastPoll = Date.now();
    document.getElementById("more").hidden = cases.length < 60;
  } catch (e) {
    body.patch(h("tr", { class: "empty-row" }, h("td", { colspan: "6" }, `Could not load the activity: ${e.message}`)));
  }
}

/* ── Activity, live: new checks appear within seconds ─────────────────── */

const act = { live: true, lastPoll: 0, lastRender: 0, busy: false };
const ACT_POLL_MS = 3000;
const sameListing = (a, b) => a.listing_id === b.listing_id && a.media_role === b.media_role;

function renderCases() {
  const body = document.getElementById("cases");
  act.lastRender = Date.now();
  body.patch(...(state.cases.length ? state.cases.map(caseRow) : [h("tr", { class: "empty-row" }, h("td", { colspan: "6" }, "No uploads match these filters."))]));
}

/** Only what arrived since the newest row on screen; a newer check of a listing replaces its older row. */
async function pollCases() {
  if (act.busy) return;
  act.busy = true;
  act.lastPoll = Date.now();
  try {
    const top = state.cases.reduce((m, c) => Math.max(m, c.id), 0);
    const q = new URLSearchParams({ view: "all", limit: "60", current: "true", after: String(top) });
    for (const k of ["outcome", "role", "min_risk", "q", "seller"]) if (state.filters[k]) q.set(k, state.filters[k]);
    const { cases } = await api(`/cases?${q}`);
    if (cases.length) {
      state.cases = [...cases, ...state.cases.filter((old) => !cases.some((n) => sameListing(n, old)))];
      renderCases();
    } else if (Date.now() - act.lastRender > 30000) renderCases(); // keep "2 min ago" honest
    loadSummary().catch(() => undefined);
  } catch (_) { /* the next poll tries again; the pill says when the last one worked */ }
  finally { act.busy = false; }
}

function actTick() {
  const on = state.page === "activity" && act.live && document.visibilityState === "visible";
  const pill = document.getElementById("act-live");
  if (pill) {
    pill.classList.toggle("is-on", on);
    const age = act.lastPoll ? Math.round((Date.now() - act.lastPoll) / 1000) : null;
    pill.querySelector(".live-pill__text").textContent = !act.live ? "Paused: new uploads are not added" : on ? `Live · checked ${age === null ? "…" : `${age}s ago`}` : "Live (waiting)";
    pill.querySelector(".live-pill__btn").textContent = act.live ? "Pause" : "Resume";
  }
  if (on && Date.now() - act.lastPoll >= ACT_POLL_MS) pollCases();
}
setInterval(actTick, 1000);
document.getElementById("act-live").querySelector(".live-pill__btn").addEventListener("click", () => { act.live = !act.live; actTick(); });

function caseRow(c) {
  const f = (c.findings || [])[0];
  return h("tr", { class: "clickable", "data-key": `c${c.id}`, tabindex: "0", onclick: () => openCase(c.id), onkeydown: (e) => { if (e.key === "Enter") openCase(c.id); } },
    h("td", {}, scoreRing(c.risk_score)),
    h("td", {}, outcomeTag(c.outcome)),
    h("td", {}, h("div", { class: "cell-title", title: c.title }, c.title), h("div", { class: "cell-sub" }, `${ROLE[c.media_role] || c.media_role} · ${c.listing_id}`)),
    h("td", {}, h("div", {}, c.seller_name || "Unnamed shop"), h("div", { class: "cell-sub" }, c.seller_id)),
    h("td", {}, h("div", { class: "cell-why" }, mainFinding(c)), f && f.detail ? h("div", { class: "cell-sub", style: "font-family:inherit;max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap", title: f.detail }, f.detail) : null),
    h("td", { class: "cell-time", title: c.created_at }, ago(c.created_at)),
  );
}

function setSellerFilter(id, name) {
  state.filters.seller = id || "";
  state.filters.sellerName = name || "";
  const chip = document.getElementById("seller-filter");
  chip.hidden = !id;
  chip.patch(...(id ? [`Shop: ${name || id}`, h("button", { type: "button", "aria-label": "Show every shop", onclick: () => { setSellerFilter(""); loadCases(); } }, "×")] : []));
}
function showSeller(s) {
  setSellerFilter(s.seller_id, s.seller_name);
  setOutcome("");
  location.hash = "#activity";
}
function setOutcome(value) {
  state.filters.outcome = value;
  for (const b of document.querySelectorAll("#outcome-seg button")) b.classList.toggle("is-on", b.dataset.outcome === value);
}

/* ── case drawer ─────────────────────────────────────────────────────── */

const drawer = document.getElementById("drawer");
async function openCase(id) {
  let c;
  try { c = await api(`/cases/${id}`); } catch (e) { alert(`Could not open the case: ${e.message}`); return; }
  renderCase(c);
  drawer.hidden = false;
  state.drawerOpen = true;
  drawer.querySelector(".drawer__panel").focus();
}
function closeDrawer() { drawer.hidden = true; state.drawerOpen = false; }
drawer.addEventListener("click", (e) => { if (e.target.closest("[data-close]")) closeDrawer(); });

function verdictLine(c) {
  if (c.outcome === "escalated") return "Hidden in PamoStore and handed to the safety lead. Images and reasons are not kept here.";
  if (c.outcome === "blocked") return "Refused automatically. The seller was told why, and nothing was published.";
  if (c.outcome === "suspicious") return c.decision === "REVIEW" ? "Held for review under the earlier policy." : "Allowed: it went live. Marked here so the shop can be watched.";
  return "Allowed: it went live. Nothing was found.";
}

function renderCase(c) {
  const flagged = new Set((c.findings || []).filter((f) => f.file).map((f) => f.file));
  const sexual = new Set((c.findings || []).filter((f) => f.category === "SEXUAL" && f.file).map((f) => f.file));
  const escalated = c.outcome === "escalated";

  document.getElementById("drawer-badges").replaceChildren(
    outcomeTag(c.outcome), lvlTag(c.risk_level || levelOf(c.risk_score), `${LEVEL[c.risk_level || levelOf(c.risk_score)].name} risk`),
    h("span", { class: "chip" }, ROLE[c.media_role] || c.media_role), h("span", { class: "muted" }, `Case #${c.id}`));

  const verdict = h("div", { class: `panel verdict verdict--${c.outcome}` },
    scoreRing(c.risk_score, true),
    h("div", {}, h("h2", { class: "verdict__title", id: "drawer-title" }, c.title),
      h("div", { class: "verdict__line" }, verdictLine(c)),
      c.engine_decision && c.engine_decision !== c.decision ? h("div", { class: "muted", style: "margin-top:4px" }, `The checks graded it ${c.engine_decision}; the store policy made it ${OUTCOME[c.outcome].toLowerCase()}.`) : null));

  const thumbs = h("div", { class: "thumbs" });
  if (escalated) thumbs.append(h("div", { class: "thumbs__none thumbs__none--escalate" }, "Images withheld: child-safety signal. Not stored here, and not to be viewed by reviewers."));
  else if (!c.thumbnails.length) thumbs.append(h("div", { class: "thumbs__none" }, c.files.length ? "No preview (video or unreadable file)" : "No photos: text only"));
  else for (const pos of c.thumbnails) {
    const file = c.files[pos] || {};
    const src = `/admin/api/cases/${c.id}/thumb/${pos}.jpg`;
    const bad = flagged.has(file.filename);
    const btn = h("button", { type: "button", class: `thumb${sexual.has(file.filename) ? " is-veiled" : ""}${bad ? " thumb--flagged" : ""}`, title: file.filename || "" },
      h("img", { src, alt: `Photo ${pos + 1}`, loading: "lazy" }), bad ? h("span", { class: "thumb__tag" }, "flagged") : null);
    btn.addEventListener("click", () => { if (btn.classList.contains("is-veiled")) { btn.classList.remove("is-veiled"); return; } openLightbox(src); });
    // What the vision model sees, so a person can judge the photo against the title themselves.
    const seen = file.top_visual_label ? file.top_visual_label.replace(/^a photo of /, "") : null;
    thumbs.append(h("figure", { class: "thumb-fig" }, btn, seen ? h("figcaption", {}, `Looks like ${seen} (${pct(file.top_visual_probability)})`) : null));
  }

  const findings = escalated
    ? h("p", { class: "muted" }, "Reasons withheld for the safety lead.")
    : (c.findings || []).length
      ? h("div", {}, c.findings.map((f) => findingCard(f, c.outcome)))
      : h("p", { class: "muted" }, "Nothing found: every check passed.");

  const facts = h("dl", { class: "facts" },
    fact("Shop", c.seller_name || "Unnamed shop"), fact("Shop id", c.seller_id), fact("Listing id", c.listing_id),
    c.media_role === "product" ? fact("Price", money(c.price_tzs)) : null, c.category ? fact("Category", c.category) : null,
    fact("Checked", `${when(c.created_at)}${c.processing_ms ? ` · ${(c.processing_ms / 1000).toFixed(1)} s` : ""}`),
    c.status === "superseded" ? fact("Status", "Replaced by a newer check") : null);

  document.getElementById("drawer-body").replaceChildren(...[
    verdict,
    h("div", { class: "panel" }, h("div", { class: "panel__head" }, h("h2", {}, "Findings"), h("span", { class: "panel__note" }, "why, and what to do")), findings),
    h("div", { class: "panel" }, h("div", { class: "panel__head" }, h("h2", {}, "Photos"), h("span", { class: "panel__note" }, flagged.size ? "flagged photos outlined in red" : "")), thumbs),
    h("div", { class: "panel" }, h("div", { class: "panel__head" }, h("h2", {}, "Listing"),
      h("button", { type: "button", class: "link", style: "border:0;background:none;cursor:pointer", onclick: () => { closeDrawer(); showSeller({ seller_id: c.seller_id, seller_name: c.seller_name }); } }, "All uploads from this shop →")),
      facts, c.description ? h("p", { class: "desc" }, c.description) : null, techTable(c, escalated)),
    c.status === "open" ? decidePanel(c) : null,
  ].filter(Boolean));
}
function fact(label, value) { return [h("div", {}, h("dt", {}, label), h("dd", {}, value))]; }

function findingCard(f, caseOutcome) {
  const level = levelOf(f.risk);
  const tag = f.outcome === "BLOCK" ? outcomeTag("blocked")
    : caseOutcome === "blocked" || caseOutcome === "escalated" ? h("span", { class: "chip" }, "Also noted")
      : f.outcome === "ALLOW" ? outcomeTag("suspicious") : h("span", { class: "chip" }, f.outcome);
  return h("div", { class: "finding" },
    h("div", { class: "finding__head" },
      tag,
      h("span", { class: "finding__label" }, f.label),
      h("span", { class: "finding__meter" }, h("span", { class: "meter" }, h("span", { style: `width:${f.risk}%;background:${LEVEL[level].color}` })), `${f.risk}`)),
    h("div", { class: "finding__detail" }, f.detail, f.file ? h("span", { class: "muted" }, ` · ${f.file}`) : null),
    f.why ? h("div", { class: "finding__why" }, h("b", {}, "Why it matters"), h("span", {}, f.why)) : null,
    f.action ? h("div", { class: "finding__act" }, h("b", {}, "What to do"), h("span", {}, f.action)) : null);
}

function techTable(c, escalated) {
  if (escalated || !c.files.length) return null;
  const rows = c.files.map((f) => h("tr", {},
    h("td", {}, f.filename || "—"),
    h("td", {}, `${pct(f.nsfw_probability)} / ${pct(f.nudenet_score)}${(f.nudenet_labels || []).length ? ` (${f.nudenet_labels.join(", ")})` : ""}`),
    h("td", {}, f.top_contraband ? `${f.top_contraband} ${pct(f.top_contraband_probability)}` : "—"),
    h("td", {}, f.top_visual_label ? `${f.top_visual_label} (${pct(f.top_visual_probability)})` : "—"),
    h("td", {}, typeof f.mismatch_score === "number" ? `${pct(f.mismatch_score)} · named item ${pct(f.claimed_probability)}` : "—"),
    h("td", {}, f.ocr_text || f.error || "—")));
  return h("details", { class: "tech", style: "margin-top:14px" }, h("summary", {}, "Model scores per photo"),
    h("div", { style: "overflow:auto" }, h("table", {}, h("thead", {}, h("tr", {}, ["File", "Nudity (classifier / detector)", "Illegal goods", "Looks like", "Mismatch", "Text in photo"].map((t) => h("th", {}, t)))), h("tbody", {}, rows))));
}

/** Only under the tiered policy (with human review): approve or refuse an open case. */
function decidePanel(c) {
  const note = h("input", { type: "text", maxlength: "500", placeholder: "Note for the record (optional)" });
  const fault = h("span", { class: "fault" });
  const go = async (verdict) => {
    fault.textContent = "";
    try {
      await api(`/cases/${c.id}/decide`, { method: "POST", body: JSON.stringify({ verdict, note: note.value }) });
      closeDrawer();
      refresh();
    } catch (e) { fault.textContent = e.message; }
  };
  return h("div", { class: "panel" }, h("h2", {}, "Decision"), h("p", { class: "muted" }, "This case was held for a person under the review policy."),
    h("div", { class: "decide" }, note, h("button", { type: "button", class: "btn btn--approve", onclick: () => go("approve") }, "Approve"), h("button", { type: "button", class: "btn btn--refuse", onclick: () => go("refuse") }, "Refuse"), fault));
}

/* ── sellers ─────────────────────────────────────────────────────────── */

async function loadSellers() {
  document.getElementById("tier-legend").patch(...Object.values(TIER).map((t, i) => lvlTag(t.cls, `${t.name} · ${["0–29", "30–59", "60–84", "85–100"][i]}`)));
  const { sellers } = await api(`/sellers?days=${Math.max(state.days, 1)}`);
  const body = document.getElementById("sellers");
  body.patch(...(sellers.length ? sellers.map((s) => h("tr", { class: "clickable", tabindex: "0", onclick: () => showSeller(s), onkeydown: (e) => { if (e.key === "Enter") showSeller(s); } },
    h("td", {}, h("div", { style: "display:flex;align-items:center;gap:10px" }, scoreRing(s.score), lvlTag(TIER[s.tier].cls, TIER[s.tier].name))),
    h("td", {}, h("div", { class: "cell-title" }, s.seller_name || "Unnamed shop"), h("div", { class: "cell-sub" }, s.seller_id)),
    h("td", { class: "num" }, num(s.checks)), h("td", { class: "num" }, num(s.allowed)), h("td", { class: "num" }, num(s.suspicious)), h("td", { class: "num" }, num(s.blocked)),
    h("td", { class: "cell-why" }, s.explanation),
    h("td", { class: "cell-time" }, ago(s.last_seen)))) : [h("tr", { class: "empty-row" }, h("td", { colspan: "8" }, "No shops uploaded anything in this period."))]));
}

/* ── reports ─────────────────────────────────────────────────────────── */

const reportForm = document.getElementById("report-form");
function setReportRange(days) {
  const end = new Date();
  const start = new Date(Date.now() - (days - 1) * 86400000);
  reportForm.start.value = isoDay(start);
  reportForm.end.value = isoDay(end);
  updateCsvLink();
}
function updateCsvLink() {
  const q = new URLSearchParams({ start: reportForm.start.value, end: reportForm.end.value });
  document.getElementById("report-csv").href = `/admin/api/report.csv?${q}`;
}
reportForm.addEventListener("input", updateCsvLink);
for (const b of reportForm.querySelectorAll("[data-days]")) b.addEventListener("click", () => setReportRange(Number(b.dataset.days)));
reportForm.addEventListener("submit", (e) => { e.preventDefault(); generateReport(); });
document.getElementById("report-print").addEventListener("click", () => window.print());

async function generateReport() {
  const box = document.getElementById("report");
  box.replaceChildren(h("p", { class: "panel__empty" }, "Preparing the report…"));
  try {
    const q = new URLSearchParams({ start: reportForm.start.value, end: reportForm.end.value });
    const r = await api(`/report?${q}`);
    state.report = r;
    renderReport(r);
    document.getElementById("report-print").disabled = false;
  } catch (e) {
    box.replaceChildren(h("p", { class: "panel__empty" }, `Could not prepare the report: ${e.message}`));
  }
}

function longDay(d) { return new Date(`${d}T00:00:00`).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" }); }

function summaryText(r) {
  const t = r.totals;
  if (!t.checks) return [`No uploads were checked between ${longDay(r.from)} and ${longDay(r.to)}.`];
  const out = [];
  out.push(`Between ${longDay(r.from)} and ${longDay(r.to)} the engine checked ${num(t.checks)} uploads from ${num(t.sellers)} shops, in ${t.avg_ms === null ? "—" : (t.avg_ms / 1000).toFixed(1)} seconds on average.`);
  const refused = t.blocked + t.escalated;
  if (refused) {
    const top = r.blocked_by[0];
    out.push(`${num(refused)} (${t.block_rate}%) were refused automatically and never published${top ? `; the main reason was ${top.label.toLowerCase()} (${top.count})` : ""}.${t.escalated ? ` ${t.escalated} raised a child-safety alert.` : ""}`);
  } else out.push("Nothing was refused.");
  if (t.suspicious) {
    const top = r.flagged_by[0];
    out.push(`${num(t.suspicious)} (${t.suspicious_rate}%) went live but were marked suspicious${top ? `, most often for: ${top.label.toLowerCase()} (${top.count})` : ""}.`);
  }
  out.push(`${num(t.allowed)} (${share(t.allowed, t.checks)}) were allowed with nothing found. Average risk was ${t.avg_risk}/100.`);
  const risky = (r.all_sellers || []).filter((s) => s.score >= 60);
  if (risky.length) out.push(`${risky.length} shop${risky.length === 1 ? " is" : "s are"} rated high risk or critical: ${risky.slice(0, 5).map((s) => s.seller_name || s.seller_id).join(", ")}${risky.length > 5 ? "…" : ""}.`);
  return out;
}

function table(head, rows, numeric = []) {
  return h("table", { class: "table" },
    h("thead", {}, h("tr", {}, head.map((x, i) => h("th", { class: numeric.includes(i) ? "num" : null }, x)))),
    h("tbody", {}, rows.length ? rows.map((row) => h("tr", {}, row.map((cell, i) => h("td", { class: numeric.includes(i) ? "num" : null }, cell)))) : [h("tr", { class: "empty-row" }, h("td", { colspan: String(head.length) }, "None"))]));
}

function renderReport(r) {
  const t = r.totals;
  const box = document.getElementById("report");
  const daily = h("canvas", { role: "img", "aria-label": "Uploads per day by outcome" });
  const kp = (label, v) => h("div", {}, h("span", {}, label), h("b", {}, v));
  box.replaceChildren(...[
    h("div", { class: "report__top" },
      h("div", { class: "report__brand" }, h("img", { class: "brand__logo", src: "/static/brand/pamostore-icon.svg", alt: "", width: "36", height: "36" }),
        h("div", {}, h("h1", {}, "Fraud & Moderation Report"), h("div", { class: "muted" }, `PamoStore · ${longDay(r.from)} – ${longDay(r.to)}`))),
      h("div", { class: "report__meta" }, h("div", {}, `Generated ${new Date().toLocaleString()}`), h("div", {}, `Prepared by ${r.prepared_by}`), h("div", {}, `Policy: ${state.policy === "binary" ? "allow or refuse" : "with human review"}`))),
    h("div", { class: "report__summary" }, summaryText(r).map((p) => h("p", {}, p))),
    h("div", { class: "report__kpis" },
      kp("Uploads checked", num(t.checks)), kp("Allowed clean", num(t.allowed)), kp("Suspicious", num(t.suspicious)),
      kp("Refused", num(t.blocked + t.escalated)), kp("Refusal rate", `${t.block_rate}%`), kp("Average risk", `${t.avg_risk}`)),
    h("h2", {}, "Uploads per day"),
    h("div", { class: "chart" }, daily),
    h("h2", {}, "Why uploads were refused"),
    table(["Reason", "Refused", "Share"], r.blocked_by.map((x) => [x.label, num(x.count), share(x.count, t.blocked + t.escalated)]), [1, 2]),
    h("h2", {}, "Why uploads were marked suspicious"),
    table(["Reason", "Marked", "Share"], r.flagged_by.map((x) => [x.label, num(x.count), share(x.count, t.suspicious)]), [1, 2]),
    h("h2", {}, "Risk spread"),
    table(["Level", "Range", "Uploads", "Share"], ["low", "medium", "high", "critical"].map((k, i) => [LEVEL[k].name, ["0–29", "30–59", "60–84", "85–100"][i], num(r.risk_levels[k] || 0), share(r.risk_levels[k] || 0, t.checks)]), [2, 3]),
    h("h2", {}, "Seller risk ratings"),
    table(["Rating", "Tier", "Shop", "Checks", "Suspicious", "Refused", "Why"],
      (r.all_sellers || []).filter((s) => s.score > 0).slice(0, 40).map((s) => [String(s.score), TIER[s.tier].name, s.seller_name || s.seller_id, num(s.checks), num(s.suspicious), num(s.blocked), s.explanation]), [0, 3, 4, 5]),
    h("h2", {}, "Refused and suspicious uploads"),
    table(["When", "Outcome", "Risk", "Shop", "Title", "Finding", "Explanation"],
      r.notable.slice().reverse().slice(0, 200).map((c) => [when(c.checked_at), OUTCOME[c.outcome], String(c.risk_score), c.seller_name || c.seller_id, c.title, c.main_finding || "—", c.explanation || "—"]), [2]),
    r.notable.length > 200 ? h("p", { class: "muted" }, `Showing the latest 200 of ${r.notable.length}. Download the CSV for all of them.`) : null,
    h("div", { class: "report__foot" }, "Risk 0–100: low < 30, medium < 60, high < 85, critical ≥ 85. Refused uploads were never published; suspicious uploads went live and are watched. Generated by the PamoStore fraud & moderation engine."),
  ].filter(Boolean));
  drawChart("report", daily, dailyConfig(r.series, { animation: false, dpr: 2 }));
}

/* ── lightbox, navigation, filters, refresh ──────────────────────────── */

const box = document.getElementById("lightbox");
function openLightbox(src) { box.querySelector("img").src = src; box.hidden = false; }
box.addEventListener("click", () => { box.hidden = true; });
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!box.hidden) box.hidden = true;
  else if (state.drawerOpen) closeDrawer();
});

function periodName() {
  return document.getElementById("period").selectedOptions[0].textContent.toLowerCase();
}

function route() {
  if (state.drawerOpen) closeDrawer(); // a case open on the last page does not cover the next one
  let page = (location.hash || "#overview").slice(1).split("?")[0];
  state.page = ["overview", "activity", "sellers", "reports", "policy"].includes(page) ? page : "overview";
  for (const s of document.querySelectorAll(".page")) s.hidden = s.id !== `page-${state.page}`;
  for (const a of document.querySelectorAll(".nav a")) a.classList.toggle("is-on", a.dataset.page === state.page);
  const sec = document.getElementById(`page-${state.page}`);
  document.getElementById("page-title").textContent = sec.dataset.title;
  document.getElementById("page-sub").textContent = sec.dataset.sub;
  document.querySelector(".period").hidden = !["overview", "sellers"].includes(state.page);
  document.title = `${sec.dataset.title} · PamoStore Fraud & Moderation`;
  refresh();
}
window.addEventListener("hashchange", route);

document.querySelector('[data-outcome="alerts"]').addEventListener("click", () => { setSellerFilter(""); setOutcome(""); state.filters.min_risk = "30"; document.querySelector('[name="min_risk"]').value = "30"; });
document.getElementById("outcome-seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  setOutcome(b.dataset.outcome);
  loadCases();
});
const filters = document.getElementById("filters");
let qTimer = null;
filters.addEventListener("input", (e) => {
  if (!e.target.name) return;
  state.filters[e.target.name] = e.target.value;
  clearTimeout(qTimer);
  qTimer = setTimeout(() => loadCases(), e.target.name === "q" ? 300 : 0);
});
filters.addEventListener("submit", (e) => e.preventDefault());
document.getElementById("more").addEventListener("click", () => loadCases(true));
document.getElementById("period").addEventListener("change", (e) => { state.days = Number(e.target.value); refresh(); });
document.getElementById("refresh").addEventListener("click", () => refresh());

async function refresh() {
  const jobs = [loadSummary().catch(() => undefined)];
  if (state.page === "overview") jobs.push(loadOverview().catch((e) => showError(e)));
  if (state.page === "activity") jobs.push(loadCases());
  if (state.page === "sellers") jobs.push(loadSellers().catch((e) => showError(e)));
  await Promise.all(jobs);
  document.getElementById("updated").textContent = `Updated ${new Date().toLocaleTimeString()}`;
}
function showError(e) {
  document.getElementById("updated").textContent = `Could not load: ${e.message}`;
}

(async () => {
  chartDefaults();
  setReportRange(30);
  try { document.getElementById("who").textContent = (await api("/me")).user; } catch (_) { /* the page itself would not have loaded */ }
  route();
  setInterval(pageTick, 1000);
})();

/*
 * Live pages: every page keeps itself current, quietly. Each refresh patches what changed (Element.patch,
 * drawChart in place), so nothing blinks. Activity runs its own faster loop.
 * A refresh waits while a case is open, a photo is enlarged, the tab is hidden, or older rows were loaded
 * (it would drop them), and never overlaps the one before.
 */
const LIVE_MS = { overview: 10_000, sellers: 15_000 };
const pageLive = { last: 0, busy: false, page: "" };
async function pageTick() {
  const every = LIVE_MS[state.page];
  if (pageLive.page !== state.page) { pageLive.page = state.page; pageLive.last = Date.now(); return; } // the page just loaded itself
  if (!every || pageLive.busy || state.drawerOpen || !box.hidden || document.visibilityState !== "visible") return;
  if (Date.now() - pageLive.last < every) return;
  pageLive.busy = true;
  try { await refresh(); } catch (_) { /* the next tick tries again */ }
  finally { pageLive.last = Date.now(); pageLive.busy = false; }
}
