"use strict";

const $ = id => document.getElementById(id);
const commitURL = sha => "https://github.com/bmad-sim/SpaceCharge.jl/commit/" + sha;
const number = new Intl.NumberFormat("en", {maximumSignificantDigits: 5});
const choices = new Map();
let observations = [];
let view = "history";

function element(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function link(text, url) {
  const a = element("a", text);
  a.href = url;
  return a;
}

function settingsText(settings) {
  return Object.entries(settings).map(([k, v]) => k + "=" + JSON.stringify(v)).join(", ");
}

function configLabel(key) {
  const {name, ...settings} = JSON.parse(key);
  const parameters = settingsText(settings);
  return parameters ? name + " · " + parameters : name;
}

// Phase 2 defines these counts using the same seeded Gaussian beam generator.
function caseFamily({name, npart, ...parameters}) {
  const counts = {"gaussian-1k": 1000, "gaussian-10k": 10000, "gaussian-100k": 100000};
  return JSON.stringify({gaussian: counts[name] === npart, name: counts[name] === npart ? "" : name, parameters});
}

function familyLabel(key) {
  const {gaussian, name, parameters} = JSON.parse(key);
  return [gaussian ? "Canonical Gaussian" : name, settingsText(parameters)].filter(Boolean).join(" · ");
}

// Linux lists allowed CPU IDs as ordered ranges, e.g. 0-3,8-11.
function bindingPrefix(mask, threads) {
  if (!mask) return "unrecorded";
  const ids = [];
  for (const part of mask.split(",")) {
    const [first, last = first] = part.split("-").map(Number);
    if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) ||
        first < 0 || last < first || last - first + 1 > threads - ids.length) return null;
    for (let id = first; id <= last; id++) ids.push(id);
  }
  return ids.length === threads ? ids.join(",") + "," : null;
}

function rowsFrom(runs) {
  return runs.flatMap(run => run.measurements.map(m => {
    const machine = {...run.machine}, software = {...run.software};
    if (run.reference_system) machine.name = run.reference_system;
    if (m.backend === "CPU") {
      delete machine.gpu;
      delete software.cuda;
    }
    // build.py serializes objects with sorted keys, including nested settings.
    const {threads, fft_threads, cpu_allowed_list, ...fixedMachine} = machine;
    const binding = m.backend === "CPU" && Number.isInteger(threads) && threads > 0 && threads === fft_threads
      ? bindingPrefix(cpu_allowed_list, threads) : null;
    return {...m, threads, binding, mask: cpu_allowed_list, family: caseFamily(m.case), machineKey: JSON.stringify({machine, software}),
      threadGroup: JSON.stringify({machine: fixedMachine, software}), caseKey: JSON.stringify(m.case),
      configKey: JSON.stringify(m.configuration), suite: run.suite_commit, source: run.source_commit,
      date: run.measured_at_utc, raw: run.raw};
  }));
}

// Each selector offers only values present after the preceding filters.
function select(key, title, values, format = String) {
  const options = [...new Set(values)].sort((a, b) => String(a).localeCompare(String(b), "en", {numeric: true}));
  const label = element("label", title);
  const menu = element("select");
  menu.id = key;
  options.forEach((value, i) => menu.add(new Option(format(value, i), value)));
  if (options.includes(choices.get(key))) menu.value = choices.get(key);
  choices.set(key, menu.value);
  menu.addEventListener("change", () => {
    choices.set(key, menu.value);
    render();
    $(key)?.focus();
  });
  label.append(menu);
  $("filters").append(label);
  return menu.value;
}

function filter(rows, field, title, format) {
  const value = select(field, title, rows.map(r => r[field]), format);
  return rows.filter(r => r[field] === value);
}

function machineLabel(key, index) {
  const {machine, software} = JSON.parse(key);
  return machine.name + " · " + (machine.threads ?? "varied") + " Julia / " + (machine.fft_threads ?? "varied") +
    " FFTW threads · " + (machine.gpu?.model || machine.cpu) + " · Julia " + software.julia +
    " · profile " + (index + 1);
}

function caseLabel(key) {
  const {name, npart, ...rest} = JSON.parse(key);
  return [name, npart.toLocaleString("en") + " particles", settingsText(rest)].filter(Boolean).join(" · ");
}

function scalingRows(rows) {
  const isNumeric = x => typeof x === "number" ||
    (Array.isArray(x) && x.length && x.every(n => typeof n === "number"));
  const axes = rows.flatMap(r => Object.keys(r.configuration).filter(k => isNumeric(r.configuration[k])));
  if (!axes.length) return {rows: [], axis: "Setting"};
  const axis = select("axis", "Numerical setting", axes);
  const withAxis = rows.filter(r => isNumeric(r.configuration[axis])).map(r => {
    const {name, [axis]: coordinate, ...fixed} = r.configuration;
    return {...r, fixed: JSON.stringify(fixed), coordinate};
  });
  const selected = filter(withAxis, "fixed", "Other constructor settings",
    key => settingsText(JSON.parse(key)) || "None");
  selected.sort((a, b) => {
    const x = [a.coordinate].flat(), y = [b.coordinate].flat();
    for (let i = 0; i < Math.min(x.length, y.length); i++) {
      if (x[i] !== y[i]) return x[i] - y[i];
    }
    return x.length - y.length;
  });
  return {rows: selected, axis};
}

function threadRows(rows) {
  // Smaller masks must use the same first cores as the widest selected mask.
  const masks = new Map(rows.map(r => [r.binding, r.mask || "Not recorded"]));
  const bindings = [...masks.keys()];
  const widest = bindings.filter(k => !bindings.some(other => other !== k && other.startsWith(k)));
  const selected = select("binding", "CPU affinity (widest run)", widest, key => masks.get(key));
  return rows.filter(r => selected.startsWith(r.binding));
}

function solverRows(rows) {
  // Each solver may have different constructor keywords. Choose one full configuration per solver.
  return [...new Set(rows.map(r => r.solver))].sort().flatMap(solver => {
    const group = rows.filter(r => r.solver === solver);
    const config = select("cfg-" + solver, solver + " configuration", group.map(r => r.configKey), configLabel);
    return group.filter(r => r.configKey === config);
  });
}

function showChart(rows, axis) {
  const chart = $("chart");
  chart.replaceChildren();
  chart.hidden = !rows.length;
  const captions = {
    history: "Revisions are ordered by their first selected observation. Each bar is the median of one run.",
    scaling: "Each bar is the median of one run at the indicated setting. The other constructor settings are fixed.",
    solvers: "Each bar is the median of one run on the same physical case and source revision."
  };
  if (axis === "Matched threads") captions.scaling = "Julia and FFTW each use the indicated thread count. Each bar is one run with the same case and solver configuration.";
  if (axis === "Particle count") captions.scaling = "Each bar is one run at the indicated particle count within the selected physical case family and solver configuration.";
  $("caption").textContent = rows.length ? captions[view] : "No recorded numerical setting for this selection.";
  if (!rows.length) return;
  const header = chart.createTHead().insertRow();
  for (const title of [axis, "Median runtime (ms)", "Configuration", "Record"]) header.append(element("th", title));
  const max = Math.max(...rows.map(r => r.median_ms));
  const body = chart.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    const category = tr.insertCell();
    if (view === "history") category.append(link(r.source.slice(0, 9), commitURL(r.source)));
    else category.textContent = view === "solvers" ? r.solver :
      (Array.isArray(r.coordinate) ? r.coordinate.join(" × ") : String(r.coordinate));
    const timing = tr.insertCell();
    timing.className = "timing";
    timing.append(element("span", number.format(r.median_ms)));
    const track = element("div"), bar = element("span");
    track.className = "track";
    bar.className = "bar";
    bar.style.width = (100 * r.median_ms / max) + "%";
    track.append(bar);
    timing.append(track);
    const config = tr.insertCell();
    const {name, ...settings} = r.configuration;
    config.append(element("span", name), element("small", settingsText(settings)));
    const provenance = tr.insertCell();
    provenance.append(link("Raw JSON", r.raw));
    if (view !== "history") provenance.append(" · ", link(r.source.slice(0, 9), commitURL(r.source)));
    provenance.append(element("small", r.date + " · " + r.samples + " samples"));
  }
}

function render() {
  $("filters").replaceChildren();
  let rows = filter(observations, "suite", "Benchmark suite revision", s => s.slice(0, 12));
  rows = filter(rows, "backend", "Backend");
  const axes = ["Constructor setting", "Particle count"];
  if (rows.some(r => r.binding !== null)) axes.push("Matched threads");
  const scaleBy = view === "scaling" ? select("scaleBy", "Scale by", axes) : null;
  const threadSweep = scaleBy === "Matched threads";
  const particleSweep = scaleBy === "Particle count";
  if (threadSweep) rows = rows.filter(r => r.binding !== null);
  const environment = threadSweep ? "threadGroup" : "machineKey";
  rows = filter(rows, environment, "Machine and software", machineLabel);
  $("environment").textContent = JSON.stringify(JSON.parse(rows[0][environment]), null, 2);
  rows = filter(rows, "precision", "Precision");
  rows = filter(rows, "measurement", "Measurement");
  rows = particleSweep ? filter(rows, "family", "Physical case family", familyLabel)
    : filter(rows, "caseKey", "Physical case", caseLabel);
  rows.sort((a, b) => a.date.localeCompare(b.date) || a.raw.localeCompare(b.raw));
  if (view !== "history") rows = filter(rows, "source", "Source revision", s => s.slice(0, 12));
  if (view !== "solvers") rows = filter(rows, "solver", "Solver");
  let axis;
  if (view === "history") {
    rows = filter(rows, "configKey", "Configuration", configLabel);
    const revisions = [...new Set(rows.map(r => r.source))];
    rows.sort((a, b) => revisions.indexOf(a.source) - revisions.indexOf(b.source));
    axis = "Source revision";
  } else if (threadSweep || particleSweep) {
    rows = filter(rows, "configKey", "Configuration", configLabel);
    if (threadSweep) rows = threadRows(rows);
    rows = rows.map(r => ({...r, coordinate: threadSweep ? r.threads : r.case.npart}))
      .sort((a, b) => a.coordinate - b.coordinate);
    axis = scaleBy;
  } else if (view === "scaling") {
    ({rows, axis} = scalingRows(rows));
  } else {
    rows = solverRows(rows);
    axis = "Solver";
  }
  $("chart-title").textContent = {history: "Runtime by revision", scaling: "Runtime by setting",
    solvers: "Runtime by solver"}[view];
  showChart(rows, axis);
}

async function start() {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error("HTTP " + response.status);
  const runs = await response.json();
  observations = rowsFrom(runs);
  $("status").textContent = observations.length ?
    runs.length + " accepted runs · " + observations.length + " measurements" :
    "No benchmark runs have been accepted yet.";
  if (!observations.length) return;
  for (const button of document.querySelectorAll("[data-view]")) {
    button.onclick = () => {
      view = button.dataset.view;
      for (const tab of document.querySelectorAll("[data-view]"))
        tab.setAttribute("aria-pressed", String(tab === button));
      render();
    };
  }
  $("explorer").hidden = false;
  render();
}

start().catch(error => { $("status").textContent = "Could not load benchmark data. " + error.message; });
