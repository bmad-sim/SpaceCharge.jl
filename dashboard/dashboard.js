"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const COMMIT_BASE = "https://github.com/bmad-sim/SpaceCharge.jl/commit/";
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

const $ = id => document.getElementById(id);
const numShort = new Intl.NumberFormat("en", {maximumSignificantDigits: 4});
const numExact = new Intl.NumberFormat("en", {maximumSignificantDigits: 5});

const selection = {};
const iterations = new Map();
let observations = [];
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

function makeSwatchSvg(color, shape, hasLine) {
  const w = hasLine ? 22 : 12;
  const h = 12;
  const cx = w / 2;
  const cy = h / 2;
  const svg = svgEl("svg", {class: "legend-swatch", width: w, height: h, viewBox: `0 0 ${w} ${h}`, "aria-hidden": "true"});
  if (hasLine) {
    svg.append(svgEl("line", {x1: 1, x2: w - 1, y1: cy, y2: cy, stroke: color, "stroke-width": 2, "stroke-linecap": "round"}));
  }
  svg.append(markerShapeEl(shape, cx, cy, 3.6, {fill: color, stroke: "#ffffff", "stroke-width": 1.1}));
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

function formatParticleCount(count) {
  if (count >= 1_000_000) return (count / 1_000_000) + "M";
  if (count >= 1_000) return (count / 1_000) + "k";
  return String(count);
}

function formatMs(val, exact = false) {
  return (exact ? numExact : numShort).format(val) + " ms";
}

function formatTickValue(value) {
  return numShort.format(value);
}

// The dataset is in acceptance order. Number each observed source revision once per suite.
function rowsFrom(runs) {
  const local = !$("preview-label").hidden;
  const rows = [];
  for (const run of runs) {
    if (!local && run.reference_system !== "NERSC Perlmutter") continue;
    if (run.machine.threads !== 1 || run.machine.fft_threads !== 1) continue;
    const label = run.label?.trim();
    for (const m of run.measurements) {
      if (m.measurement !== "end_to_end") continue;
      const machine = {...run.machine, name: run.reference_system || run.machine.name};
      const software = {...run.software};
      if (m.backend === "CPU") {
        delete machine.gpu;
        delete software.cuda;
      }
      const device = m.backend === "CPU" ? "CPU" : "GPU";
      const suite = run.suite_commit;
      if (!iterations.has(suite)) iterations.set(suite, new Map());
      const revisions = iterations.get(suite);
      if (!revisions.has(run.source_commit)) {
        revisions.set(run.source_commit, {number: revisions.size + 1, labels: new Set()});
      }
      const revision = revisions.get(run.source_commit);
      if (label) revision.labels.add(label);
      rows.push({
        ...m, id: rows.length, suite, source: run.source_commit, date: run.measured_at_utc,
        iteration: revision.number, revisionLabels: revision.labels, device,
        environment: canonicalJson({machine, software}), caseKey: canonicalJson(m.case),
        configKey: canonicalJson(m.configuration)
      });
    }
  }
  return rows;
}

function renderTabs(solvers) {
  const tabs = $("solver-tabs");
  tabs.replaceChildren();
  if (solvers.length === 1) {
    tabs.removeAttribute("role");
    tabs.append(el("strong", {id: "only-solver"}, solvers[0]));
    $("solver-panel").setAttribute("role", "region");
    $("solver-panel").setAttribute("aria-labelledby", "only-solver");
    return;
  }
  solvers.forEach((solver, index) => {
    const active = solver === selection.solver;
    const tab = el("button", {id: "solver-" + index, role: "tab", type: "button",
      "aria-controls": "solver-panel", "aria-selected": active, tabindex: active ? 0 : -1}, solver);
    const activate = value => {
      selection.solver = value;
      render();
      tabs.querySelector('[aria-selected="true"]').focus();
    };
    tab.onclick = () => activate(solver);
    tab.onkeydown = event => {
      const next = {ArrowLeft: (index + solvers.length - 1) % solvers.length,
        ArrowRight: (index + 1) % solvers.length, Home: 0, End: solvers.length - 1}[event.key];
      if (next !== undefined) {
        event.preventDefault();
        activate(solvers[next]);
      }
    };
    tabs.append(tab);
    if (active) $("solver-panel").setAttribute("aria-labelledby", tab.id);
  });
}

function renderDeviceToggle() {
  const control = $("device-toggle");
  control.replaceChildren();
  const devices = ["CPU", "GPU"].filter(d => observations.some(r => r.device === d));
  if (!selection.device) selection.device = devices[0];
  if (devices.length === 1) {
    control.append(el("span", {class: "fixed-value"}, devices[0]));
    return;
  }
  for (const device of devices) {
    const button = el("button", {type: "button", "aria-pressed": selection.device === device}, device);
    button.onclick = () => {
      selection.device = device;
      render();
      control.querySelector('[aria-pressed="true"]').focus();
    };
    control.append(button);
  }
}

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

function showTooltip(obs, px, py) {
  if (selectedObsId === obs.id) return;
  const tip = $("tooltip");
  tip.replaceChildren();

  tip.append(el("div", {class: "tooltip-main"}, formatMs(obs.median_ms)));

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

function openPopover(obs, px, py) {
  selectedObsId = obs.id;
  hideTooltip();

  const pop = $("point-popover");
  pop.replaceChildren();

  const metric = el("div", {class: "popover-metric"}, formatMs(obs.median_ms, true));

  pop.append(el("div", {class: "popover-head"}, metric,
    el("button", {type: "button", class: "popover-close", "aria-label": "Close details", onclick: closePopover}, "×")
  ));

  const dl = el("dl", {class: "popover-dl"});
  const addRow = (k, valNode) => {
    dl.append(el("dt", null, k), el("dd", null, valNode));
  };

  if (obs.revisionLabels.size) {
    addRow(obs.revisionLabels.size === 1 ? "Label" : "Labels", [...obs.revisionLabels].join(" · "));
  }
  addRow("Measured", obs.date.replace("T", " ").replace(/Z$/, " UTC"));
  for (const [label, sha] of [["Commit", obs.source], ["Suite", obs.suite]]) {
    if (sha) addRow(label, el("a", {href: COMMIT_BASE + sha, class: "mono", text: shortHash(sha, 9)}));
  }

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

function buildSeriesList(rows) {
  // Both precisions must use matching constructor settings for each method.
  const methodOf = r => r.solver === "IGF3D"
    ? ({direct: "Direct", potential_fd: "Potential FD"}[r.configuration.field_method] || r.configuration.name)
    : "";
  const latestConfig = new Map(rows.map(r => [methodOf(r), r.configKey]));
  const series = new Map();
  for (const row of rows) {
    const method = methodOf(row);
    if (row.configKey !== latestConfig.get(method)) continue;
    const label = method ? method + " · " + row.precision : row.precision;
    if (!series.has(label)) series.set(label, new Map());
    // Rows follow submission order; a repeat supplies the latest observation for that revision.
    series.get(label).set(row.source, row);
  }
  return [...series.keys()].sort().map((label, index) => {
    const points = [...series.get(label).values()].sort((a, b) => a.iteration - b.iteration);
    const {configuration, precision} = points[0];
    const style = (configuration.field_method === "potential_fd" ? 2 : 0) + (precision === "Float64" ? 1 : 0);
    return {label, index, points, color: PALETTE[style], shape: SHAPES[style],
      hasLine: points.some((p, i) => i > 0 && p.iteration === points[i - 1].iteration + 1)};
  });
}

function drawHistoryPlot(seriesList, revisions) {
  const count = revisions.size;
  const points = seriesList.flatMap(s => s.points);
  const highestLabelled = new Map();
  for (const point of points) {
    if (!point.revisionLabels.size) continue;
    const previous = highestLabelled.get(point.iteration);
    if (!previous || point.median_ms > previous.median_ms) highestLabelled.set(point.iteration, point);
  }
  const tagged = [...highestLabelled.values()].sort((a, b) => a.iteration - b.iteration);
  const svg = $("plot-svg");
  const stage = $("plot-stage");
  svg.replaceChildren();
  renderedPoints = new Map();

  const width = Math.max(320, Math.round(stage.clientWidth - 16) || 760);
  const height = Math.round(Math.max(320, Math.min(440, width * 0.46)));

  const allY = points.map(p => p.median_ms);
  const ySpec = computeLinearTicks(Math.min(...allY), Math.max(...allY), 5);
  const yTickLabels = ySpec.ticks.map(formatTickValue);
  const maxYChars = Math.max(3, ...yTickLabels.map(s => s.length));

  const margin = {
    top: tagged.length ? 32 : 18,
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

  const padX = Math.min(28, plotW * 0.05);
  const xMap = k => count === 1 ? margin.left + plotW / 2
    : margin.left + padX + (k - 1) * (plotW - 2 * padX) / (count - 1);
  const stride = Math.max(1, Math.ceil(count / Math.max(2, Math.floor(plotW / 55))));
  const ticks = new Set([count]);
  for (let k = 1; k <= count; k += stride) ticks.add(k);
  const xTicks = [...ticks].sort((a, b) => a - b).map(k => ({pos: xMap(k), label: String(k)}));

  // Horizontal grid & Y axis
  const gridGroup = svgEl("g");
  ySpec.ticks.forEach((v, i) => {
    const py = yMap(v);
    if (v !== 0) {
      gridGroup.append(svgEl("line", {class: "grid-line", x1: margin.left, x2: width - margin.right, y1: py, y2: py}));
    }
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
  svg.append(svgEl("text", {class: "axis-title", x: margin.left + plotW / 2, y: height - 10, "text-anchor": "middle"}, "Iteration"));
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

  const pointNodes = [];
  for (const s of seriesList) {
    const groupEl = svgEl("g", {class: "series-group", "data-series": s.index});
    for (const [i, obs] of s.points.entries()) {
      const px = xMap(obs.iteration);
      const py = yMap(obs.median_ms);
      const previous = s.points[i - 1];
      if (previous && previous.iteration === obs.iteration - 1) {
        groupEl.append(svgEl("line", {class: "series-line", stroke: s.color,
          x1: xMap(previous.iteration), y1: yMap(previous.median_ms), x2: px, y2: py}));
      }
      const aria = s.label + ", iteration " + obs.iteration + ", " + formatMs(obs.median_ms);
      const pt = svgEl("g", {
        class: "obs-point",
        tabindex: "0",
        role: "button",
        "aria-label": aria,
        "data-iteration": obs.iteration,
        "data-id": obs.id,
        "data-source": obs.source
      });

      pt.append(svgEl("circle", {class: "obs-hit", cx: px, cy: py, r: 12}));
      pt.append(svgEl("circle", {class: "obs-ring", cx: px, cy: py, r: 8.5}));
      pt.append(markerShapeEl(s.shape, px, py, 4.3, {class: "obs-mark", fill: s.color}));

      const onHoverIn = () => {
        hoverGuide.setAttribute("x1", px);
        hoverGuide.setAttribute("x2", px);
        hoverGuide.setAttribute("visibility", "visible");
        showTooltip(obs, px, py);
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
        else openPopover(obs, px, py);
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
      renderedPoints.set(obs.id, {obs, px, py});
    }

    svg.append(groupEl);
  }

  // Center each label above the highest visible marker for that iteration.
  tagged.forEach(({iteration, revisionLabels, median_ms}, i) => {
    const x = xMap(iteration);
    const left = i ? (x + xMap(tagged[i - 1].iteration)) / 2 : 0;
    const right = i + 1 < tagged.length ? (x + xMap(tagged[i + 1].iteration)) / 2 : width;
    const halfWidth = Math.max(0, Math.min(x - left, right - x) - 2);
    const text = [...revisionLabels].join(" · ");
    const box = svgEl("foreignObject", {
      x: x - halfWidth, y: yMap(median_ms) - 26, width: 2 * halfWidth, height: 18, "pointer-events": "none"
    });
    box.append(el("div", {class: "iteration-tag", title: text}, text));
    svg.append(box);
  });
}

function renderPlot() {
  if (!lastPlotState) return;
  const {seriesList, revisions} = lastPlotState;
  hideTooltip();
  renderLegend(seriesList);
  drawHistoryPlot(seriesList, revisions);

  if (selectedObsId !== null) {
    const entry = renderedPoints.get(selectedObsId);
    if (entry) {
      openPopover(entry.obs, entry.px, entry.py);
    } else {
      closePopover();
    }
  }
}

/* ---------- Main Render Pipeline ---------- */

function render() {
  closePopover();
  const solvers = [...new Set(observations.map(r => r.solver))].sort();
  if (!selection.solver) selection.solver = solvers.includes("IGF3D") ? "IGF3D" : solvers[0];
  renderTabs(solvers);
  renderDeviceToggle();

  const solverRows = observations.filter(r => r.solver === selection.solver);
  const deviceRows = solverRows.filter(r => r.device === selection.device);
  const available = new Set((deviceRows.length ? deviceRows : solverRows).map(r => r.suite));
  const suite = [...iterations.keys()].filter(s => available.has(s)).at(-1);
  const suiteRows = solverRows.filter(r => r.suite === suite);
  const workload = suiteRows.at(-1);
  $("workload").textContent = formatParticleCount(workload.case.npart) + " particles";

  let rows = suiteRows.filter(r => r.device === selection.device && r.caseKey === workload.caseKey);
  $("plot-stage").hidden = !rows.length;
  $("device-empty").hidden = Boolean(rows.length);
  if (!rows.length) {
    lastPlotState = null;
    $("legend").replaceChildren();
    $("device-empty").textContent = `No ${selection.device} measurements for ${selection.solver} yet.`;
    return;
  }
  const environment = rows.at(-1).environment;
  rows = rows.filter(r => r.environment === environment);
  lastPlotState = {seriesList: buildSeriesList(rows), revisions: iterations.get(suite)};
  renderPlot();
}

async function start() {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error("HTTP " + response.status);
  const runs = await response.json();
  observations = rowsFrom(Array.isArray(runs) ? runs : []);

  if (!observations.length) {
    $("status").textContent = "No end-to-end benchmark history yet.";
    return;
  }

  $("status").hidden = true;
  $("explorer").hidden = false;

  document.addEventListener("click", ev => {
    const pop = $("point-popover");
    if (!pop.hidden && !ev.target.closest("#point-popover") && !ev.target.closest(".obs-point")) {
      closePopover();
    }
  });

  document.addEventListener("keydown", ev => {
    if (ev.key !== "Escape") return;
    closePopover();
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
