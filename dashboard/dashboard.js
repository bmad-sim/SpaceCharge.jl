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

function rowsFrom(runs) {
  return runs.flatMap(run => run.measurements.map(m => {
    const machine = {...run.machine}, software = {...run.software};
    if (run.reference_system) machine.name = run.reference_system;
    if (m.backend === "CPU") {
      delete machine.gpu;
      delete software.cuda;
    }
    // build.py serializes objects with sorted keys, including nested settings.
    const {threads, ...fixedMachine} = machine;
    return {...m, threads, machineKey: JSON.stringify({machine, software}),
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
  return machine.name + " · " + (machine.threads ?? "varied") + " Julia / " + machine.fft_threads +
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
  if (axis === "Julia threads") captions.scaling = "Each bar is one run. The solver configuration, hardware, software and FFTW threads are fixed.";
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
  const threadSweep = view === "scaling" && rows[0].backend === "CPU" &&
    select("scaleBy", "Scale by", ["Constructor setting", "Julia threads"]) === "Julia threads";
  const environment = threadSweep ? "threadGroup" : "machineKey";
  rows = filter(rows, environment, "Machine and software", machineLabel);
  $("environment").textContent = JSON.stringify(JSON.parse(rows[0][environment]), null, 2);
  rows = filter(rows, "precision", "Precision");
  rows = filter(rows, "measurement", "Measurement");
  rows = filter(rows, "caseKey", "Physical case", caseLabel);
  rows.sort((a, b) => a.date.localeCompare(b.date) || a.raw.localeCompare(b.raw));
  if (view !== "history") rows = filter(rows, "source", "Source revision", s => s.slice(0, 12));
  if (view !== "solvers") rows = filter(rows, "solver", "Solver");
  let axis;
  if (view === "history") {
    rows = filter(rows, "configKey", "Configuration", configLabel);
    const revisions = [...new Set(rows.map(r => r.source))];
    rows.sort((a, b) => revisions.indexOf(a.source) - revisions.indexOf(b.source));
    axis = "Source revision";
  } else if (threadSweep) {
    rows = filter(rows, "configKey", "Configuration", configLabel)
      .map(r => ({...r, coordinate: r.threads})).sort((a, b) => a.threads - b.threads);
    axis = "Julia threads";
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
