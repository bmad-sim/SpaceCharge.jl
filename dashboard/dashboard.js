"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const COMMIT_BASE = "https://github.com/bmad-sim/SpaceCharge.jl/commit/";
const MONTH_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const PALETTE = [
  "#0b6e66", // deep teal
  "#c2571a", // burnt orange
  "#2563a6", // cobalt
  "#8b3d88", // plum
  "#4e8a2f", // forest
  "#b38600", // ochre
  "#b8324a", // crimson
  "#4b6478"  // slate
];

const SHAPES = ["circle", "square", "diamond", "triangle-up", "triangle-down", "hexagon"];

const FILTER_ORDER = ["solver", "caseKey", "suite", "backend", "machineKey", "precision", "measurement"];

const $ = id => document.getElementById(id);
const numShort = new Intl.NumberFormat("en", {maximumSignificantDigits: 4});
const numExact = new Intl.NumberFormat("en", {maximumSignificantDigits: 5});

const choices = new Map();
const explicitChoices = new Set();

let observations = [];
let settingsOpen = false;
let selectedObsId = null;
let lastPlotState = null;
let renderedPoints = new Map();
let resizeRaf = null;

/* ---------- DOM & SVG Helpers ---------- */

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs && typeof attrs === "object") {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, String(v));
    }
  } else if (attrs !== undefined && attrs !== null) {
    node.textContent = String(attrs);
  }
  for (const child of children) {
    if (child !== undefined && child !== null) node.append(child);
  }
  return node;
}

function svgEl(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (text !== undefined) node.textContent = String(text);
  return node;
}

function markerShapeEl(shape, cx, cy, r, attrs = {}) {
  if (shape === "square") {
    const half = r * 0.88;
    return svgEl("rect", {x: cx - half, y: cy - half, width: half * 2, height: half * 2, rx: 1, ...attrs});
  }
  if (shape === "diamond") {
    const d = r * 1.22;
    return svgEl("polygon", {points: `${cx},${cy - d} ${cx + d},${cy} ${cx},${cy + d} ${cx - d},${cy}`, ...attrs});
  }
  if (shape === "triangle-up") {
    const top = r * 1.24;
    const base = r * 0.92;
    const w = r * 1.16;
    return svgEl("polygon", {points: `${cx},${cy - top} ${cx + w},${cy + base} ${cx - w},${cy + base}`, ...attrs});
  }
  if (shape === "triangle-down") {
    const bot = r * 1.24;
    const base = r * 0.92;
    const w = r * 1.16;
    return svgEl("polygon", {points: `${cx},${cy + bot} ${cx + w},${cy - base} ${cx - w},${cy - base}`, ...attrs});
  }
  if (shape === "hexagon") {
    const rad = r * 1.14;
    const pts = [];
    for (let i = 0; i < 6; i++) {
      const ang = (-90 + i * 60) * Math.PI / 180;
      pts.push(`${(cx + rad * Math.cos(ang)).toFixed(2)},${(cy + rad * Math.sin(ang)).toFixed(2)}`);
    }
    return svgEl("polygon", {points: pts.join(" "), ...attrs});
  }
  return svgEl("circle", {cx, cy, r, ...attrs});
}

function makeSwatchSvg(color, shape, hasLine, compact = false) {
  const w = compact ? 12 : (hasLine ? 22 : 12);
  const h = 12;
  const cx = w / 2;
  const cy = h / 2;
  const svg = svgEl("svg", {class: "legend-swatch", width: w, height: h, viewBox: `0 0 ${w} ${h}`, "aria-hidden": "true"});
  if (hasLine && !compact) {
    svg.append(svgEl("line", {x1: 1, x2: w - 1, y1: cy, y2: cy, stroke: color, "stroke-width": 2, "stroke-linecap": "round"}));
  }
  svg.append(markerShapeEl(shape, cx, cy, compact ? 3.5 : 3.6, {fill: color, stroke: "#ffffff", "stroke-width": 1.1}));
  return svg;
}

function shortHash(sha, len = 8) {
  return typeof sha === "string" ? sha.slice(0, len) : "";
}

/* ---------- Formatting ---------- */

function canonicalJson(val) {
  if (Array.isArray(val)) return "[" + val.map(canonicalJson).join(",") + "]";
  if (val && typeof val === "object") {
    return "{" + Object.keys(val).sort().map(k => JSON.stringify(k) + ":" + canonicalJson(val[k])).join(",") + "}";
  }
  return JSON.stringify(val);
}

function medianOf(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function formatMs(val, exact = false) {
  return (exact ? numExact : numShort).format(val) + " ms";
}

function formatCompactCount(n) {
  if (!Number.isFinite(n)) return String(n);
  if (Math.abs(n) >= 1e6 && n % 1e6 === 0) return (n / 1e6) + "M";
  if (Math.abs(n) >= 1e3 && n % 1e3 === 0) return (n / 1e3) + "k";
  return n.toLocaleString("en");
}

function formatTickValue(value) {
  return numShort.format(value);
}

function pad2(n) {
  return n < 10 ? "0" + n : String(n);
}

function formatUTCFull(ts, fallbackStr, withSeconds = false) {
  if (!Number.isFinite(ts)) return fallbackStr || "Unknown";
  const d = new Date(ts);
  const date = `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}`;
  const time = withSeconds
    ? `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())}`
    : `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}`;
  return `${date} ${time} UTC`;
}

function formatUTCShortDate(ts, includeYear = true) {
  const d = new Date(ts);
  const md = `${MONTH_SHORT[d.getUTCMonth()]} ${d.getUTCDate()}`;
  return includeYear ? `${md}, ${d.getUTCFullYear()}` : md;
}

function formatUTCMonth(ts) {
  const d = new Date(ts);
  return `${MONTH_SHORT[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}

function settingsText(settings) {
  return Object.entries(settings).map(([k, v]) => k + "=" + JSON.stringify(v)).join(", ");
}

/* ---------- Data Normalization ---------- */

function rowsFrom(runs) {
  let obsId = 0;
  return runs.flatMap(run => (run.measurements || []).map(m => {
    const machine = {...(run.machine || {})};
    const software = {...(run.software || {})};
    if (run.reference_system) machine.name = run.reference_system;
    if (m.backend === "CPU") {
      delete machine.gpu;
      delete software.cuda;
    }
    const parsedTime = Date.parse(run.measured_at_utc);
    return {
      ...m,
      id: obsId++,
      machineKey: canonicalJson({machine, software}),
      caseKey: canonicalJson(m.case || {}),
      configKey: canonicalJson(m.configuration || {}),
      suite: run.suite_commit || "",
      source: run.source_commit || "",
      date: run.measured_at_utc || "",
      timestamp: Number.isFinite(parsedTime) ? parsedTime : null,
      raw: run.raw || ""
    };
  }));
}

/* ---------- Human-Readable Disambiguated Labels ---------- */

function disambiguate(values, primaryFn, detailFns = []) {
  const labels = new Map(values.map(v => [v, primaryFn(v)]));
  for (const detailFn of detailFns) {
    const groups = new Map();
    for (const v of values) {
      const label = labels.get(v);
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(v);
    }
    for (const group of groups.values()) {
      if (group.length < 2) continue;
      const details = group.map(v => detailFn(v));
      if (new Set(details).size > 1) {
        group.forEach((v, i) => {
          if (details[i]) labels.set(v, labels.get(v) + " · " + details[i]);
        });
      }
    }
  }
  const finalGroups = new Map();
  for (const v of values) {
    const label = labels.get(v);
    if (!finalGroups.has(label)) finalGroups.set(label, []);
    finalGroups.get(label).push(v);
  }
  for (const group of finalGroups.values()) {
    if (group.length < 2) continue;
    group.forEach((v, i) => labels.set(v, `${labels.get(v)} (${i + 1})`));
  }
  return labels;
}

function shortCpu(cpu) {
  if (!cpu) return "";
  return cpu.replace(/\(R\)|\(TM\)|Processor|CPU|@.*$/gi, "").replace(/\s+/g, " ").trim();
}

function machineLabelMap(keys) {
  const parsed = new Map(keys.map(k => [k, JSON.parse(k)]));
  return disambiguate(
    keys,
    k => {
      const {machine, software} = parsed.get(k);
      const parts = [machine.name || "System"];
      if (machine.threads !== undefined || machine.fft_threads !== undefined) {
        parts.push(machine.threads === machine.fft_threads && machine.threads !== undefined
          ? machine.threads + "t"
          : `${machine.threads ?? "?"}/${machine.fft_threads ?? "?"}t`);
      }
      if (machine.gpu?.model) parts.push(machine.gpu.model);
      if (software.julia) parts.push("Julia " + software.julia);
      return parts.join(" · ");
    },
    [
      k => shortCpu(parsed.get(k).machine.cpu),
      k => parsed.get(k).software.cuda?.runtime ? "CUDA " + parsed.get(k).software.cuda.runtime : "",
      k => parsed.get(k).machine.cpu_allowed_list ? "CPUs " + parsed.get(k).machine.cpu_allowed_list : ""
    ]
  );
}

function suiteLabelMap(suiteValues, rows) {
  const stats = new Map();
  for (const s of suiteValues) {
    const subset = rows.filter(r => r.suite === s);
    const maxTs = Math.max(0, ...subset.map(r => r.timestamp ?? 0));
    const runs = new Set(subset.map(r => r.raw || r.date)).size;
    stats.set(s, {maxTs, runs});
  }
  const ordered = [...suiteValues].sort((a, b) => stats.get(b).maxTs - stats.get(a).maxTs || b.localeCompare(a));
  const labels = disambiguate(
    ordered,
    s => {
      const {maxTs, runs} = stats.get(s);
      const dateStr = maxTs > 0 ? formatUTCMonth(maxTs) : "Suite";
      const prefix = ordered.length > 1 && s === ordered[0] ? "Latest · " : "";
      return `${prefix}${dateStr} (${runs} ${runs === 1 ? "run" : "runs"})`;
    },
    [
      s => {
        const {maxTs} = stats.get(s);
        return maxTs > 0 ? formatUTCShortDate(maxTs, true) : "";
      }
    ]
  );
  return {ordered, labels};
}

function caseLabel(key) {
  const {name = "Case", npart, ...rest} = JSON.parse(key);
  let base = name;
  if (npart !== undefined && npart !== null) {
    const compact = formatCompactCount(npart);
    const hasCount = typeof name === "string" && (
      name.toLowerCase().includes(compact.toLowerCase()) || name.includes(String(npart))
    );
    base = hasCount ? name : `${name} (${compact})`;
  }
  const extra = settingsText(rest);
  return extra ? `${base} · ${extra}` : base;
}

function configLabelMap(configKeys, activeSolver) {
  const parsed = new Map(configKeys.map(k => [k, JSON.parse(k)]));
  const labels = new Map();
  const groups = new Map();
  for (const [key, {name, ...settings}] of parsed) {
    const base = name && name !== activeSolver ? name : settingsText(settings) || name || "Default";
    if (!groups.has(base)) groups.set(base, []);
    groups.get(base).push(key);
  }
  for (const [base, keys] of groups) {
    const fields = [...new Set(keys.flatMap(k => Object.keys(parsed.get(k))))].sort()
      .filter(field => new Set(keys.map(k => JSON.stringify(parsed.get(k)[field]))).size > 1);
    for (const key of keys) {
      const suffix = fields.map(field => {
        const v = parsed.get(key)[field];
        if (field === "grid_size" && Array.isArray(v)) return v.join("×");
        return field + "=" + (v === undefined ? "—" : JSON.stringify(v));
      });
      labels.set(key, [base, ...suffix].join(" · "));
    }
  }
  return labels;
}

function fullConfigText(key) {
  const {name, ...settings} = JSON.parse(key);
  const params = settingsText(settings);
  if (name && params) return `${name} (${params})`;
  return name || params || "Default";
}

/* ---------- Cohort & Coverage Scoring ---------- */

function compareTuples(a, b) {
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

function chartCoverageScore(group) {
  const configs = new Map();
  for (const row of group) {
    if (!configs.has(row.configKey)) configs.set(row.configKey, {sources: new Set(), times: new Set()});
    const config = configs.get(row.configKey);
    config.sources.add(row.source);
    config.times.add(row.date);
  }
  const observed = [...configs.values()];
  return [
    Math.max(...observed.map(config => config.sources.size)),
    observed.filter(config => config.times.size > 1).length,
    configs.size,
    group.length,
    Math.max(...group.map(row => row.timestamp ?? 0))
  ];
}

function bestChartIn(rows) {
  const groups = new Map();
  for (const r of rows) {
    const key = [r.suite, r.backend, r.machineKey, r.precision, r.measurement, r.solver, r.caseKey].join("\0");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  let best = null;
  let bestScore = null;
  for (const group of groups.values()) {
    const score = chartCoverageScore(group);
    if (!bestScore || compareTuples(score, bestScore) > 0) {
      bestScore = score;
      best = group[0];
    }
  }
  return {sample: best, score: bestScore || [0]};
}

function applySeed(sample) {
  if (!sample) return;
  for (const k of FILTER_ORDER) {
    if (sample[k] !== undefined && sample[k] !== null) choices.set(k, sample[k]);
  }
}

/* ---------- Control Filtering ---------- */

function pickValue(key, options, scoreOptionFn) {
  const saved = choices.get(key);
  if (saved !== undefined && options.includes(saved)) return saved;
  if (saved !== undefined) explicitChoices.delete(key);

  let chosen = options[0];
  if (scoreOptionFn && options.length > 1) {
    let bestScore = null;
    for (const opt of options) {
      const sc = scoreOptionFn(opt);
      if (!bestScore || compareTuples(sc, bestScore) > 0) {
        bestScore = sc;
        chosen = opt;
      }
    }
  }
  choices.set(key, chosen);
  return chosen;
}

function addSelectControl(container, key, labelText, options, formatFn, selectedValue) {
  const selectEl = el("select", {id: "ctrl-" + key});
  for (const value of options) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = formatFn(value);
    selectEl.add(opt);
  }
  selectEl.value = selectedValue;
  selectEl.addEventListener("change", () => {
    choices.set(key, selectEl.value);
    explicitChoices.add(key);
    for (const field of FILTER_ORDER.slice(FILTER_ORDER.indexOf(key) + 1)) {
      if (!explicitChoices.has(field)) choices.delete(field);
    }
    closePopover();
    render();
    const focused = $("ctrl-" + key);
    if (focused) focused.focus();
  });
  container.append(el("label", {class: "field"}, el("span", null, labelText), selectEl));
}

function filterStep(rows, field, opts = {}) {
  const {
    label = field,
    placement = "cohort-if-multi", // "primary" | "cohort-if-multi"
    orderFn = null,
    labelMap = null,
    formatFn = String
  } = opts;

  let options = [...new Set(rows.map(r => r[field]))];
  options = orderFn
    ? orderFn(options)
    : options.sort((a, b) => String(a).localeCompare(String(b), "en", {numeric: true}));
  if (!options.length) return {rows: [], value: null};

  const value = pickValue(field, options, opt => bestChartIn(rows.filter(r => r[field] === opt)).score);
  const filtered = rows.filter(r => r[field] === value);
  const fmt = labelMap ? (v => labelMap.get(v) ?? formatFn(v)) : formatFn;

  if (placement === "primary") {
    addSelectControl($("primary-controls"), field, label, options, fmt, value);
  } else if (placement === "cohort-if-multi" && options.length > 1) {
    addSelectControl($("cohort-controls"), field, label, options, fmt, value);
  }

  return {rows: filtered, value};
}

/* ---------- Axis Scales & Ticks ---------- */

function niceStep(rawStep) {
  if (!Number.isFinite(rawStep) || rawStep <= 0) return 1;
  const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const frac = rawStep / pow;
  const nice = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 2.5 ? 2.5 : frac <= 5 ? 5 : 10;
  return nice * pow;
}

function computeLinearTicks(minVal, maxVal, targetCount = 5) {
  let lo = Math.min(0, minVal);
  let hi = maxVal;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return {min: 0, max: 1, ticks: [0, 0.5, 1], step: 0.5};
  if (lo === hi) {
    hi = lo === 0 ? 1 : hi * 1.25;
  } else {
    hi = hi * 1.08;
  }
  const step = niceStep((hi - lo) / Math.max(2, targetCount - 1));
  const niceMin = Math.floor(lo / step + 1e-12) * step;
  const niceMax = Math.ceil(hi / step - 1e-12) * step;
  const ticks = [];
  for (let i = 0; i <= 20; i++) {
    const v = niceMin + i * step;
    if (v > niceMax + step * 1e-6) break;
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return {min: niceMin, max: niceMax, ticks, step};
}

function computeTimeTicks(tMin, tMax, maxTicks) {
  const span = tMax - tMin;
  const dMin = new Date(tMin);
  const dMax = new Date(tMax);
  const sameYear = dMin.getUTCFullYear() === dMax.getUTCFullYear();
  const sameDay = sameYear && dMin.getUTCMonth() === dMax.getUTCMonth() && dMin.getUTCDate() === dMax.getUTCDate();

  const fixedSteps = [
    {ms: 1e3, kind: "sec"}, {ms: 5e3, kind: "sec"}, {ms: 15e3, kind: "sec"}, {ms: 30e3, kind: "sec"},
    {ms: 60e3, kind: "min"}, {ms: 5 * 60e3, kind: "min"}, {ms: 15 * 60e3, kind: "min"}, {ms: 30 * 60e3, kind: "min"},
    {ms: 3600e3, kind: "hour"}, {ms: 2 * 3600e3, kind: "hour"}, {ms: 3 * 3600e3, kind: "hour"},
    {ms: 6 * 3600e3, kind: "hour"}, {ms: 12 * 3600e3, kind: "hour"},
    {ms: 86400e3, kind: "day"}, {ms: 2 * 86400e3, kind: "day"}, {ms: 5 * 86400e3, kind: "day"},
    {ms: 7 * 86400e3, kind: "day"}, {ms: 14 * 86400e3, kind: "day"}
  ];

  const targetStep = span / Math.max(2, maxTicks);
  const ticks = [];
  let chosenKind = "day";

  const chosenFixed = fixedSteps.find(s => s.ms >= targetStep);
  if (chosenFixed) {
    chosenKind = chosenFixed.kind;
    const step = chosenFixed.ms;
    const first = Math.ceil(tMin / step) * step;
    for (let t = first; t <= tMax; t += step) ticks.push(t);
  } else {
    const approxMonths = targetStep / (30.4375 * 86400e3);
    const monthStep = approxMonths <= 1 ? 1 : approxMonths <= 2 ? 2 : approxMonths <= 3 ? 3 : approxMonths <= 6 ? 6 : 12;
    chosenKind = monthStep >= 12 ? "year" : "month";
    let y = dMin.getUTCFullYear();
    let m = Math.floor(dMin.getUTCMonth() / monthStep) * monthStep;
    while (true) {
      const t = Date.UTC(y, m, 1);
      if (t > tMax) break;
      if (t >= tMin) ticks.push(t);
      m += monthStep;
      while (m >= 12) { m -= 12; y += 1; }
    }
  }

  if (ticks.length < 2) {
    ticks.length = 0;
    ticks.push(tMin, tMax);
  }

  const formatTick = t => {
    const d = new Date(t);
    if (sameDay) {
      const hh = pad2(d.getUTCHours());
      const mm = pad2(d.getUTCMinutes());
      return chosenKind === "sec" ? `${hh}:${mm}:${pad2(d.getUTCSeconds())}` : `${hh}:${mm}`;
    }
    if (chosenKind === "sec" || chosenKind === "min" || chosenKind === "hour") {
      return `${MONTH_SHORT[d.getUTCMonth()]} ${d.getUTCDate()} ${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}`;
    }
    if (chosenKind === "day") return formatUTCShortDate(t, !sameYear);
    if (chosenKind === "month") return sameYear ? MONTH_SHORT[d.getUTCMonth()] : formatUTCMonth(t);
    return String(d.getUTCFullYear());
  };

  return {
    ticks: ticks.map(t => ({value: t, label: formatTick(t)})),
    axisTitle: sameDay ? `Measured time (UTC · ${formatUTCShortDate(tMin, true)})` : "Measured time (UTC)"
  };
}

/* ---------- Tooltip & Dismissible Point Popover ---------- */

function stageCoords(px, py) {
  const stageRect = $("plot-stage").getBoundingClientRect();
  const svg = $("plot-svg");
  const svgRect = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  const sx = vb && vb.width ? svgRect.width / vb.width : 1;
  const sy = vb && vb.height ? svgRect.height / vb.height : 1;
  return {
    x: (svgRect.left - stageRect.left) + px * sx,
    y: (svgRect.top - stageRect.top) + py * sy
  };
}

function positionOverlay(box, px, py, offset = 14) {
  const stage = $("plot-stage");
  const pos = stageCoords(px, py);
  const w = box.offsetWidth;
  const h = box.offsetHeight;
  let left = pos.x - w / 2;
  let top = pos.y - h - offset;
  if (top < 6) top = pos.y + offset;
  if (top + h > stage.clientHeight - 6) top = Math.max(6, stage.clientHeight - h - 6);
  left = Math.max(8, Math.min(stage.clientWidth - w - 8, left));
  box.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
}

function hideTooltip() {
  $("tooltip").hidden = true;
}

function showTooltip(obs, series, px, py) {
  if (selectedObsId === obs.id) return;
  const tip = $("tooltip");
  tip.replaceChildren();

  tip.append(el("div", {class: "tooltip-series"}, makeSwatchSvg(series.color, series.shape, false, true), el("span", null, series.label)));

  const main = el("div", {class: "tooltip-main"}, formatMs(obs.median_ms));
  if (obs.samples !== undefined) {
    main.append(el("span", {class: "tooltip-samples"}, `${obs.samples} samples`));
  }
  tip.append(main);
  tip.append(el("div", {class: "tooltip-meta"}, formatUTCFull(obs.timestamp, obs.date, false)));
  if (obs.source) {
    tip.append(el("div", {class: "tooltip-meta"}, "Commit ", el("span", {class: "tooltip-mono"}, shortHash(obs.source, 9))));
  }

  tip.hidden = false;
  positionOverlay(tip, px, py, 14);
}

function syncPointHighlights(activeId, activeSource) {
  for (const node of $("plot-svg").querySelectorAll(".obs-point")) {
    const id = Number(node.dataset.id);
    const src = node.dataset.source;
    node.classList.toggle("is-selected", id === activeId);
    node.classList.toggle("same-commit", Boolean(activeSource) && src === activeSource && id !== activeId);
  }
}

function closePopover() {
  selectedObsId = null;
  $("point-popover").hidden = true;
  syncPointHighlights(null, null);
}

function openPopover(obs, series, px, py) {
  selectedObsId = obs.id;
  hideTooltip();

  const pop = $("point-popover");
  pop.replaceChildren();

  const head = el("div", {class: "popover-head"},
    el("div", {class: "popover-title"}, makeSwatchSvg(series.color, series.shape, false, true), el("span", null, series.label)),
    el("button", {type: "button", class: "popover-close", "aria-label": "Close details", onclick: closePopover}, "×")
  );
  pop.append(head);

  const metric = el("div", {class: "popover-metric"}, formatMs(obs.median_ms, true));
  if (obs.samples !== undefined) metric.append(el("span", null, `${obs.samples} samples`));
  pop.append(metric);

  const dl = el("dl", {class: "popover-dl"});
  const addRow = (k, valNode) => {
    dl.append(el("dt", null, k), el("dd", null, valNode));
  };

  addRow("Measured", formatUTCFull(obs.timestamp, obs.date, true));
  if (obs.source) {
    addRow("Commit", el("a", {href: COMMIT_BASE + obs.source, class: "mono", text: shortHash(obs.source, 9)}));
  }
  const fullCfg = fullConfigText(obs.configKey);
  if (fullCfg !== series.label) addRow("Config", fullCfg);
  if (obs.suite) addRow("Suite", el("span", {class: "mono", text: shortHash(obs.suite, 9)}));
  if (obs.raw) addRow("Record", el("a", {href: obs.raw, text: "Raw JSON"}));

  pop.append(dl);
  pop.hidden = false;
  positionOverlay(pop, px, py, 16);
  syncPointHighlights(obs.id, obs.source);
}

/* ---------- Series Legend & SVG History Plot ---------- */

function highlightLegendSeries(seriesIndex) {
  for (const g of $("plot-svg").querySelectorAll(".series-group")) {
    g.classList.toggle("is-dimmed", seriesIndex !== null && Number(g.dataset.series) !== seriesIndex);
  }
  for (const li of $("legend").querySelectorAll(".legend-item")) {
    li.classList.toggle("is-dimmed", seriesIndex !== null && Number(li.dataset.series) !== seriesIndex);
  }
}

function renderLegend(seriesList) {
  const ul = $("legend");
  ul.replaceChildren();
  seriesList.forEach((s, idx) => {
    const li = el("li", {class: "legend-item", "data-series": idx},
      makeSwatchSvg(s.color, s.shape, s.hasLine),
      el("span", null, s.label)
    );
    if (seriesList.length > 1) {
      li.addEventListener("pointerenter", ev => {
        if (ev.pointerType === "mouse") highlightLegendSeries(idx);
      });
      li.addEventListener("pointerleave", () => highlightLegendSeries(null));
    }
    ul.append(li);
  });
}

function buildSeriesList(rows, activeSolver) {
  const byConfig = new Map();
  for (const r of rows) {
    if (!byConfig.has(r.configKey)) byConfig.set(r.configKey, []);
    byConfig.get(r.configKey).push(r);
  }
  const keys = [...byConfig.keys()];
  const labels = configLabelMap(keys, activeSolver);
  keys.sort((a, b) => labels.get(a).localeCompare(labels.get(b), "en", {numeric: true}));

  const allHaveTime = rows.every(r => r.timestamp !== null);
  const dateOrder = allHaveTime ? null : [...new Set(rows.map(r => r.date))].sort();

  return keys.map((key, idx) => {
    const list = byConfig.get(key).sort((a, b) => {
      if (a.timestamp !== null && b.timestamp !== null && a.timestamp !== b.timestamp) return a.timestamp - b.timestamp;
      return a.date.localeCompare(b.date) || a.raw.localeCompare(b.raw) || a.id - b.id;
    });

    const bucketMap = new Map();
    for (const r of list) {
      const xKey = allHaveTime ? String(r.timestamp) : r.date;
      const xVal = allHaveTime ? r.timestamp : dateOrder.indexOf(r.date);
      if (!bucketMap.has(xKey)) bucketMap.set(xKey, {xKey, xVal, rows: []});
      bucketMap.get(xKey).rows.push(r);
    }
    const xGroups = [...bucketMap.values()].map(g => {
      const ys = g.rows.map(r => r.median_ms);
      return {...g, medianY: medianOf(ys), minY: Math.min(...ys), maxY: Math.max(...ys)};
    });

    return {
      key,
      index: idx,
      label: labels.get(key),
      color: PALETTE[idx % PALETTE.length],
      shape: SHAPES[idx % SHAPES.length],
      rows: list,
      xGroups,
      hasLine: xGroups.length >= 2
    };
  });
}

function drawHistoryPlot(rows, seriesList) {
  const svg = $("plot-svg");
  const stage = $("plot-stage");
  svg.replaceChildren();
  renderedPoints = new Map();

  const width = Math.max(320, Math.round(stage.clientWidth - 16) || 760);
  const height = Math.round(Math.max(320, Math.min(440, width * 0.46)));

  const allHaveTime = rows.every(r => r.timestamp !== null);
  const allX = allHaveTime
    ? [...new Set(rows.map(r => r.timestamp))].sort((a, b) => a - b)
    : [...new Set(rows.map(r => r.date))].sort();

  const allY = rows.map(r => r.median_ms);
  const ySpec = computeLinearTicks(Math.min(...allY), Math.max(...allY), 5);
  const yTickLabels = ySpec.ticks.map(formatTickValue);
  const maxYChars = Math.max(3, ...yTickLabels.map(s => s.length));

  const margin = {
    top: 18,
    right: 22,
    bottom: 52,
    left: Math.min(86, Math.max(54, 28 + maxYChars * 7.2))
  };
  const plotW = Math.max(160, width - margin.left - margin.right);
  const plotH = Math.max(160, height - margin.top - margin.bottom);

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);

  const yMap = v => margin.top + plotH * (1 - (v - ySpec.min) / (ySpec.max - ySpec.min || 1));

  let xMap;
  let xTicks = [];
  let xAxisTitle = "Measured time (UTC)";

  if (allX.length === 1) {
    xMap = () => margin.left + plotW / 2;
    const label = allHaveTime ? formatUTCFull(allX[0], rows[0].date, false) : (allX[0] || "Run");
    xTicks = [{pos: margin.left + plotW / 2, label}];
  } else if (allHaveTime) {
    const tMin = allX[0];
    const tMax = allX[allX.length - 1];
    const padX = Math.min(28, plotW * 0.05);
    xMap = t => margin.left + padX + ((t - tMin) / (tMax - tMin || 1)) * (plotW - 2 * padX);
    const maxTicks = Math.max(2, Math.min(7, Math.floor((plotW - 2 * padX) / 108)));
    const timeSpec = computeTimeTicks(tMin, tMax, maxTicks);
    xTicks = timeSpec.ticks.map(t => ({pos: xMap(t.value), label: t.label}));
    xAxisTitle = timeSpec.axisTitle;
  } else {
    const padX = Math.min(40, plotW * 0.07);
    xMap = idx => margin.left + padX + (idx / (allX.length - 1)) * (plotW - 2 * padX);
    const step = Math.max(1, Math.ceil(allX.length / Math.max(2, Math.floor(plotW / 110))));
    xTicks = allX.map((d, i) => ({pos: xMap(i), label: d})).filter((_, i) => i % step === 0 || i === allX.length - 1);
  }

  // Horizontal grid & Y axis
  const gridGroup = svgEl("g");
  ySpec.ticks.forEach((v, i) => {
    const py = yMap(v);
    gridGroup.append(svgEl("line", {class: "grid-line", x1: margin.left, x2: width - margin.right, y1: py, y2: py}));
    gridGroup.append(svgEl("text", {class: "tick-label", x: margin.left - 9, y: py + 4, "text-anchor": "end"}, yTickLabels[i]));
  });
  svg.append(gridGroup);

  svg.append(svgEl("line", {class: "axis-line", x1: margin.left, x2: width - margin.right, y1: margin.top + plotH, y2: margin.top + plotH}));

  // X ticks (skip colliding labels)
  const xAxisGroup = svgEl("g");
  let lastRight = -Infinity;
  for (const tick of xTicks) {
    const estW = tick.label.length * 6.4;
    xAxisGroup.append(svgEl("line", {class: "axis-tick", x1: tick.pos, x2: tick.pos, y1: margin.top + plotH, y2: margin.top + plotH + 5}));
    if (tick.pos - estW / 2 >= lastRight + 8 || xTicks.length === 1) {
      xAxisGroup.append(svgEl("text", {class: "tick-label", x: tick.pos, y: margin.top + plotH + 19, "text-anchor": "middle"}, tick.label));
      lastRight = tick.pos + estW / 2;
    }
  }
  svg.append(xAxisGroup);

  // Axis titles
  svg.append(svgEl("text", {class: "axis-title", x: margin.left + plotW / 2, y: height - 10, "text-anchor": "middle"}, xAxisTitle));
  svg.append(svgEl("text", {
    class: "axis-title",
    x: 15,
    y: margin.top + plotH / 2,
    "text-anchor": "middle",
    transform: `rotate(-90 15 ${margin.top + plotH / 2})`
  }, "Median runtime (ms)"));

  // Hover vertical guide
  const hoverGuide = svgEl("line", {
    class: "hover-guide",
    x1: 0, x2: 0,
    y1: margin.top, y2: margin.top + plotH,
    visibility: "hidden"
  });
  svg.append(hoverGuide);

  // Compute point positions and resolve exact X/Y overlaps gently across all series
  const allPlaced = [];
  for (const s of seriesList) {
    for (const g of s.xGroups) {
      g.px = xMap(g.xVal);
      g.pyMedian = yMap(g.medianY);
      for (const r of g.rows) {
        allPlaced.push({obs: r, series: s, basePx: g.px, px: g.px, py: yMap(r.median_ms), xKey: g.xKey});
      }
    }
  }

  const byXBucket = new Map();
  for (const p of allPlaced) {
    if (!byXBucket.has(p.xKey)) byXBucket.set(p.xKey, []);
    byXBucket.get(p.xKey).push(p);
  }
  for (const bucket of byXBucket.values()) {
    if (bucket.length < 2) continue;
    bucket.sort((a, b) => a.py - b.py || a.series.index - b.series.index || a.obs.id - b.obs.id);
    let start = 0;
    while (start < bucket.length) {
      let end = start + 1;
      while (end < bucket.length && Math.abs(bucket[end].py - bucket[start].py) < 5) end++;
      const k = end - start;
      if (k > 1) {
        const spread = Math.min(5.5, 22 / (k - 1));
        for (let i = 0; i < k; i++) {
          bucket[start + i].px = bucket[start + i].basePx + (i - (k - 1) / 2) * spread;
        }
      }
      start = end;
    }
  }

  // Draw series lines, repeat whiskers, and markers
  const pointNodes = [];
  const placedBySeries = new Map(seriesList.map(s => [s.index, []]));
  for (const p of allPlaced) placedBySeries.get(p.series.index).push(p);

  for (const s of seriesList) {
    const groupEl = svgEl("g", {class: "series-group", "data-series": s.index});

    if (s.hasLine) {
      const pts = s.xGroups.map(g => `${g.px.toFixed(2)},${g.pyMedian.toFixed(2)}`).join(" ");
      groupEl.append(svgEl("polyline", {class: "series-line", stroke: s.color, points: pts}));
    }

    for (const g of s.xGroups) {
      if (g.rows.length > 1 && g.maxY > g.minY) {
        groupEl.append(svgEl("line", {
          class: "spread-whisker",
          stroke: s.color,
          x1: g.px, x2: g.px,
          y1: yMap(g.maxY), y2: yMap(g.minY)
        }));
      }
    }

    for (const p of placedBySeries.get(s.index)) {
      const {obs, px, py, basePx} = p;
      const aria = `${s.label}: ${formatMs(obs.median_ms)}, ${formatUTCFull(obs.timestamp, obs.date, false)}${obs.source ? ", commit " + shortHash(obs.source, 9) : ""}`;
      const pt = svgEl("g", {
        class: "obs-point",
        tabindex: "0",
        role: "button",
        "aria-label": aria,
        "data-id": obs.id,
        "data-source": obs.source
      });

      pt.append(svgEl("circle", {class: "obs-hit", cx: px, cy: py, r: 12}));
      pt.append(svgEl("circle", {class: "obs-ring", cx: px, cy: py, r: 8.5}));
      pt.append(markerShapeEl(s.shape, px, py, 4.3, {class: "obs-mark", fill: s.color}));

      const onHoverIn = () => {
        hoverGuide.setAttribute("x1", basePx);
        hoverGuide.setAttribute("x2", basePx);
        hoverGuide.setAttribute("visibility", "visible");
        showTooltip(obs, s, px, py);
        if (obs.source) {
          for (const node of pointNodes) {
            const nid = Number(node.dataset.id);
            node.classList.toggle("same-commit", node.dataset.source === obs.source && nid !== obs.id);
          }
        }
      };

      const onHoverOut = () => {
        hoverGuide.setAttribute("visibility", "hidden");
        hideTooltip();
        const active = selectedObsId !== null ? renderedPoints.get(selectedObsId)?.obs : null;
        syncPointHighlights(selectedObsId, active?.source);
      };

      const toggleSelect = () => {
        if (selectedObsId === obs.id) closePopover();
        else openPopover(obs, s, px, py);
      };

      pt.addEventListener("pointerenter", onHoverIn);
      pt.addEventListener("pointerleave", onHoverOut);
      pt.addEventListener("focus", onHoverIn);
      pt.addEventListener("blur", onHoverOut);
      pt.addEventListener("click", ev => {
        ev.stopPropagation();
        toggleSelect();
      });
      pt.addEventListener("keydown", ev => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          toggleSelect();
        } else if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
          ev.preventDefault();
          const cur = pointNodes.indexOf(pt);
          const next = ev.key === "ArrowRight" ? cur + 1 : cur - 1;
          if (next >= 0 && next < pointNodes.length) pointNodes[next].focus();
        }
      });

      groupEl.append(pt);
      pointNodes.push(pt);
      renderedPoints.set(obs.id, {obs, series: s, px, py});
    }

    svg.append(groupEl);
  }
}

function renderPlot() {
  if (!lastPlotState) return;
  const {rows, seriesList} = lastPlotState;
  const svg = $("plot-svg");
  const empty = $("empty-state");
  hideTooltip();

  if (!rows.length) {
    svg.replaceChildren();
    svg.hidden = true;
    $("legend").replaceChildren();
    empty.hidden = false;
    empty.textContent = "No observations available for this selection.";
    closePopover();
    return;
  }

  svg.hidden = false;
  empty.hidden = true;
  renderLegend(seriesList);
  drawHistoryPlot(rows, seriesList);

  if (selectedObsId !== null) {
    const entry = renderedPoints.get(selectedObsId);
    if (entry) {
      openPopover(entry.obs, entry.series, entry.px, entry.py);
    } else {
      closePopover();
    }
  }
}

/* ---------- Main Render Pipeline ---------- */

function renderCohortMeta(sample, envLabel) {
  const meta = $("cohort-meta");
  meta.replaceChildren();
  if (!sample) return;
  const items = [
    ["Backend", sample.backend],
    ["Precision", sample.precision],
    ["Measurement", sample.measurement],
    ["System", envLabel]
  ];
  if (sample.suite) items.push(["Suite", shortHash(sample.suite, 9), true]);
  for (const [k, v, isMono] of items) {
    if (!v) continue;
    meta.append(el("div", {class: "cohort-meta-item"},
      el("dt", null, k),
      el("dd", isMono ? {class: "mono"} : null, v)
    ));
  }
}

function render() {
  $("primary-controls").replaceChildren();
  $("cohort-controls").replaceChildren();

  // At most two direct controls: Solver and Case
  const solverRes = filterStep(observations, "solver", {label: "Solver", placement: "primary"});
  let rows = solverRes.rows;

  const caseRes = filterStep(rows, "caseKey", {label: "Case", placement: "primary", formatFn: caseLabel});
  rows = caseRes.rows;

  // Matched cohort filters (all live inside Settings when >1 option exists)
  const suiteVals = [...new Set(rows.map(r => r.suite))];
  const {ordered: orderedSuites, labels: suiteLabels} = suiteLabelMap(suiteVals, rows);
  rows = filterStep(rows, "suite", {
    label: "Benchmark suite",
    orderFn: () => orderedSuites,
    labelMap: suiteLabels
  }).rows;

  rows = filterStep(rows, "backend", {label: "Backend"}).rows;

  const envVals = [...new Set(rows.map(r => r.machineKey))];
  const envLabels = machineLabelMap(envVals);
  const envRes = filterStep(rows, "machineKey", {label: "System", labelMap: envLabels});
  rows = envRes.rows;

  rows = filterStep(rows, "precision", {label: "Precision"}).rows;
  rows = filterStep(rows, "measurement", {label: "Measurement"}).rows;

  // Populate Settings provenance
  const sample = rows[0] || null;
  renderCohortMeta(sample, envRes.value ? envLabels.get(envRes.value) : "");
  $("environment").textContent = sample ? JSON.stringify(JSON.parse(sample.machineKey), null, 2) : "";

  const activeSolver = solverRes.value || "";
  const seriesList = buildSeriesList(rows, activeSolver);
  lastPlotState = {rows, seriesList};
  renderPlot();
}

/* ---------- Startup ---------- */

async function start() {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error("HTTP " + response.status);
  const runs = await response.json();
  observations = rowsFrom(Array.isArray(runs) ? runs : []);

  if (!observations.length) {
    $("status").textContent = "No benchmark runs have been accepted yet.";
    return;
  }

  $("status").hidden = true;
  $("explorer").hidden = false;

  applySeed(bestChartIn(observations).sample);

  const settingsBtn = $("settings-toggle");
  const settingsPanel = $("settings-panel");
  settingsBtn.addEventListener("click", () => {
    settingsOpen = !settingsOpen;
    settingsBtn.setAttribute("aria-expanded", String(settingsOpen));
    settingsPanel.hidden = !settingsOpen;
  });

  document.addEventListener("click", ev => {
    const pop = $("point-popover");
    if (!pop.hidden && !ev.target.closest("#point-popover") && !ev.target.closest(".obs-point")) {
      closePopover();
    }
  });

  document.addEventListener("keydown", ev => {
    if (ev.key !== "Escape") return;
    if (!$("point-popover").hidden) {
      closePopover();
    } else if (settingsOpen) {
      settingsOpen = false;
      settingsBtn.setAttribute("aria-expanded", "false");
      settingsPanel.hidden = true;
      settingsBtn.focus();
    }
  });

  if (typeof ResizeObserver !== "undefined") {
    const observer = new ResizeObserver(() => {
      if (resizeRaf) cancelAnimationFrame(resizeRaf);
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = null;
        renderPlot();
      });
    });
    observer.observe($("plot-stage"));
  }

  render();
}

start().catch(error => {
  $("status").hidden = false;
  $("status").textContent = "Could not load benchmark data: " + error.message;
});
