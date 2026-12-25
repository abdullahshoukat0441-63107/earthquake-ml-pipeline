// app.js - the earthquake web app.
//
// Two things happen here:
//   1. Dashboard: reads the pipeline file (data/earthquakes.json) or, if it is
//      missing, the live USGS feed, and draws the exploratory charts.
//   2. Predict:   runs the scikit-learn pipeline exported by export_model.py
//      (data/ml_model.json) in the browser via ml_predict.js.

const LIVE_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson";
const SNAPSHOT_URL = "data/earthquakes.json";
const MODEL_URL = "data/ml_model.json";

let allQuakes = [];
let eqModel = null;
const charts = {};

const $ = (id) => document.getElementById(id);
const num = new Intl.NumberFormat("en-US");
const dayFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
const whenFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "UTC" });

Chart.defaults.font.family = "'Source Sans 3', 'Segoe UI', system-ui, sans-serif";
Chart.defaults.font.size = 12.5;
Chart.defaults.color = "#5c6b80";

// ---------- small helpers ----------
function magColor(m) {
  if (m < 2) return "#8fb8c9";
  if (m < 4) return "#3f86a8";
  if (m < 5) return "#e3a23b";
  if (m < 6) return "#e0663c";
  return "#c4243b";
}
const regionOf = (place) => place.split(",").pop().trim();
const dayKey = (t) => new Date(t).toISOString().slice(0, 10);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function correlation(a, b) {
  const n = a.length, ma = a.reduce((x, y) => x + y, 0) / n, mb = b.reduce((x, y) => x + y, 0) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return sab / Math.sqrt(saa * sbb) || 0;
}
function countBy(list, keyFn) {
  const out = {};
  list.forEach((e) => { const k = keyFn(e); out[k] = (out[k] || 0) + 1; });
  return out;
}

// ---------- getting the data ----------
function fromGeoJSON(geo) {
  return geo.features
    .filter((f) => f.properties.mag != null && f.properties.place && f.geometry.coordinates[2] != null)
    .map((f) => ({
      id: f.id,
      place: f.properties.place,
      region: regionOf(f.properties.place),
      magnitude: f.properties.mag,
      depth_km: f.geometry.coordinates[2],
      longitude: f.geometry.coordinates[0],
      latitude: f.geometry.coordinates[1],
      time: f.properties.time,
      tsunami: f.properties.tsunami,
    }));
}

async function loadData(forceLive) {
  if (!forceLive) {
    try {
      const res = await fetch(SNAPSHOT_URL, { cache: "no-cache" });
      if (res.ok) {
        const snap = await res.json();
        if (Array.isArray(snap.earthquakes) && snap.earthquakes.length) {
          return { rows: snap.earthquakes, label: "pipeline file from " + new Date(snap.generated_at).toLocaleString() };
        }
      }
    } catch (err) { /* no snapshot, fall through to the live feed */ }
  }
  const res = await fetch(LIVE_URL);
  if (!res.ok) throw new Error("USGS answered with status " + res.status);
  return { rows: fromGeoJSON(await res.json()), label: "live from USGS, loaded " + new Date().toLocaleTimeString() };
}

function currentQuakes() {
  const minMag = Number($("minMag").value);
  const text = $("search").value.trim().toLowerCase();
  return allQuakes.filter((e) => e.magnitude >= minMag && (!text || e.place.toLowerCase().includes(text)));
}

// ---------- dashboard drawing ----------
function drawTrace(list) {
  const c = $("trace"), dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  const t0 = list.reduce((m, e) => Math.min(m, e.time), Infinity);
  const t1 = list.reduce((m, e) => Math.max(m, e.time), -Infinity);
  const mid = (h - 16) / 2;

  g.strokeStyle = "#c3cdd9";
  g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke();

  [...list].sort((a, b) => a.magnitude - b.magnitude).forEach((e) => {
    const x = 6 + ((e.time - t0) / (t1 - t0 || 1)) * (w - 12);
    const reach = Math.max(1, ((e.magnitude + 1) / 8) * (mid - 2));
    g.strokeStyle = magColor(e.magnitude);
    g.globalAlpha = e.magnitude >= 4 ? 1 : 0.6;
    g.lineWidth = e.magnitude >= 5 ? 2.5 : 1;
    g.beginPath(); g.moveTo(x, mid - reach); g.lineTo(x, mid + reach); g.stroke();
  });

  g.globalAlpha = 1;
  g.fillStyle = "#5c6b80"; g.font = "12px sans-serif";
  g.textAlign = "left"; g.fillText(dayFmt.format(t0), 6, h - 3);
  g.textAlign = "right"; g.fillText(dayFmt.format(t1), w - 6, h - 3);
}

function makeChart(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), config);
}
function axes(x, y) {
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { display: false } },
    scales: { x: { title: { display: true, text: x } }, y: { title: { display: true, text: y } } },
  };
}
function pointTooltip() {
  return { callbacks: { label: (ctx) => `M ${ctx.raw.q.magnitude.toFixed(1)} - ${ctx.raw.q.place}` } };
}

function renderFacts(list) {
  const top = list.reduce((a, b) => (b.magnitude > a.magnitude ? b : a));
  const days = Object.keys(countBy(list, (e) => dayKey(e.time))).length;
  const tsunamis = list.filter((e) => e.tsunami === 1).length;
  const facts = [
    [num.format(list.length), `earthquakes, about ${num.format(Math.round(list.length / days))} a day`],
    ["M " + top.magnitude.toFixed(1), "was the strongest, " + esc(top.place)],
    [Math.round(median(list.map((e) => e.depth_km))) + " km", "typical depth (the median)"],
    [num.format(tsunamis), "had a tsunami warning"],
  ];
  $("facts").innerHTML = facts.map(([n, t]) => `<div><dt>${n}</dt><dd>${t}</dd></div>`).join("");
  $("lede").innerHTML =
    `${num.format(list.length)} earthquakes were recorded worldwide. The strongest, a magnitude ${top.magnitude.toFixed(1)}, ` +
    `struck ${esc(top.place)} on ${dayFmt.format(top.time)}.`;
}

function renderCharts(list) {
  const bins = countBy(list, (e) => Math.floor(e.magnitude * 2) / 2);
  const keys = Object.keys(bins).map(Number).sort((a, b) => a - b);
  makeChart("cMag", {
    type: "bar",
    data: { labels: keys.map((k) => k.toFixed(1)), datasets: [{ data: keys.map((k) => bins[k]), backgroundColor: keys.map(magColor) }] },
    options: axes("Magnitude (bins of 0.5)", "Earthquakes"),
  });
  const small = list.filter((e) => e.magnitude < 3).length / list.length;
  $("n1").textContent = `${Math.round(small * 100)}% of them were below magnitude 3, which most people would not feel.`;

  const regions = Object.entries(countBy(list, (e) => e.region)).sort((a, b) => b[1] - a[1]).slice(0, 10);
  makeChart("cReg", {
    type: "bar",
    data: { labels: regions.map((r) => r[0]), datasets: [{ data: regions.map((r) => r[1]), backgroundColor: "#3f86a8" }] },
    options: { ...axes("Earthquakes", ""), indexAxis: "y" },
  });
  $("n2").textContent = regions.length ? `${regions[0][0]} came first with ${num.format(regions[0][1])} earthquakes.` : "";

  const perDay = countBy(list, (e) => dayKey(e.time));
  const days = Object.keys(perDay).sort();
  makeChart("cDay", {
    type: "line",
    data: { labels: days.map((d) => dayFmt.format(new Date(d))), datasets: [{ data: days.map((d) => perDay[d]), borderColor: "#2f6f8f", backgroundColor: "rgba(63,134,168,.15)", fill: true, tension: 0.25, pointRadius: 2 }] },
    options: axes("Day (UTC)", "Earthquakes"),
  });
  const busiest = days.reduce((a, b) => (perDay[b] > perDay[a] ? b : a));
  $("n3").textContent = `The busiest day was ${dayFmt.format(new Date(busiest))} with ${num.format(perDay[busiest])}.`;

  makeChart("cDepth", {
    type: "scatter",
    data: { datasets: [{ data: list.map((e) => ({ x: e.depth_km, y: e.magnitude, q: e })), parsing: false, pointRadius: 2, pointBackgroundColor: list.map((e) => magColor(e.magnitude)) }] },
    options: { ...axes("Depth (km)", "Magnitude"), plugins: { legend: { display: false }, tooltip: pointTooltip() } },
  });
  const r = correlation(list.map((e) => e.depth_km), list.map((e) => e.magnitude));
  $("n4").textContent = `The depth-magnitude correlation is ${r.toFixed(2)}.`;

  makeChart("cMap", {
    type: "scatter",
    data: { datasets: [{
      data: list.map((e) => ({ x: e.longitude, y: e.latitude, q: e })), parsing: false,
      pointRadius: list.map((e) => 1.5 + Math.max(0, e.magnitude - 2) * 1.1),
      pointBackgroundColor: list.map((e) => magColor(e.magnitude)),
      pointBorderColor: list.map((e) => (e.tsunami ? "#16213a" : "transparent")),
      pointBorderWidth: list.map((e) => (e.tsunami ? 2 : 0)),
    }] },
    options: { ...axes("Longitude", "Latitude"), scales: {
      x: { min: -180, max: 180, title: { display: true, text: "Longitude" } },
      y: { min: -90, max: 90, title: { display: true, text: "Latitude" } } },
      plugins: { legend: { display: false }, tooltip: pointTooltip() } },
  });
  $("n5").textContent = "Dots are sized and coloured by magnitude; dark outlines mark tsunami warnings.";
}

function renderTable(list) {
  const rows = list.filter((e) => !$("onlyTsunami").checked || e.tsunami === 1)
    .sort((a, b) => b.magnitude - a.magnitude).slice(0, 15);
  const guess = (e) => {
    if (!eqModel) return "…";
    const p = eqModel.predict(e.depth_km, e.latitude, e.longitude, e.region);
    return `<span class="mag" style="color:${magColor(p)}">M ${p.toFixed(1)}</span>`;
  };
  $("rows").innerHTML = rows.length
    ? rows.map((e) => `<tr><td class="mag" style="color:${magColor(e.magnitude)}">${e.magnitude.toFixed(1)}</td><td>${esc(e.place)}</td>` +
        `<td>${whenFmt.format(e.time)}</td><td>${Math.round(e.depth_km)} km</td><td>${e.tsunami ? '<span class="pill">Warning</span>' : "No"}</td><td>${guess(e)}</td></tr>`).join("")
    : `<tr><td colspan="6">No earthquakes with a tsunami warning in this selection.</td></tr>`;
}

function render() {
  $("minMagOut").textContent = Number($("minMag").value).toFixed(1);
  const list = currentQuakes();
  $("dash").hidden = !list.length;
  $("empty").hidden = list.length > 0;
  $("trace").style.visibility = list.length ? "visible" : "hidden";
  if (!list.length) return;
  renderFacts(list);
  drawTrace(list);
  renderCharts(list);
  renderTable(list);
}

// ---------- tabs ----------
const TABS = ["dashboard", "predict"];
const openingTab = location.hash.slice(1);

function showTab(name) {
  if (!TABS.includes(name)) name = "dashboard";
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  TABS.forEach((t) => { $("view-" + t).hidden = (t !== name); });
  if (name === "dashboard") {
    const list = currentQuakes();
    if (list.length) drawTrace(list);   // the canvas sizes to zero while hidden
  }
  if (name === "predict" && !predict.ready) predict.init();
  history.replaceState(null, "", "#" + name);
}

// ---------- predict ----------
// The trained scikit-learn pipeline was exported to data/ml_model.json by
// export_model.py. ml_predict.js replays it in the browser: same imputation,
// same scaling, same one-hot encoding, same 100 trees.
const predict = {
  ready: false, picked: null,

  async init() {
    try {
      eqModel = await EQML.load(MODEL_URL);
      this.buildRegionSelect();
      $("pRegion").value = "CA";
      this.wire();
      this.renderMetrics();
      this.renderMlCharts();
      this.update();
      $("predictLoading").hidden = true;
      $("predictBody").hidden = false;
      this.ready = true;
    } catch (err) {
      $("predictLoading").textContent = "Could not load the model file (" + err.message + "). Run python export_model.py and reload.";
    }
  },

  buildRegionSelect() {
    const frequent = eqModel.meta.frequent_regions.slice().sort();
    const options = frequent.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`);
    options.push(`<option value="Chile">Rare region (shared bucket)</option>`);
    options.push(`<option value="__unknown__">Unseen region (all-zero encoding)</option>`);
    $("pRegion").innerHTML = options.join("");
  },

  wire() {
    const sync = (slider, out, digits) => {
      $(out).textContent = Number($(slider).value).toFixed(digits);
      $(slider).addEventListener("input", () => {
        $(out).textContent = Number($(slider).value).toFixed(digits);
        this.update();
      });
    };
    sync("pDepth", "pDepthOut", 0);
    sync("pLat", "pLatOut", 1);
    sync("pLon", "pLonOut", 1);
    $("pRegion").addEventListener("change", () => this.update());
    $("surprise").addEventListener("click", () => this.pickRealQuake());
    $("resetInputs").addEventListener("click", () => this.reset());
  },

  magClass(m) {
    if (m < 2) return ["Micro", "#e4ebf2", "#16213a"];
    if (m < 4) return ["Minor", "#dde6ee", "#16213a"];
    if (m < 5) return ["Light", "#f7e8cf", "#8a5a12"];
    if (m < 6) return ["Moderate", "#fbe3d5", "#a34a1d"];
    if (m < 7) return ["Strong", "#fbe3e6", "#a0182d"];
    if (m < 8) return ["Major", "#f6cfd4", "#8e1626"];
    return ["Great", "#c4243b", "#ffffff"];
  },

  update() {
    if (!eqModel) return;
    const depth = Number($("pDepth").value);
    const lat = Number($("pLat").value);
    const lon = Number($("pLon").value);
    const region = $("pRegion").value;
    const mag = eqModel.predict(depth, lat, lon, region);

    $("predMag").textContent = mag.toFixed(2);
    $("predMag").style.color = magColor(Math.min(mag, 7));
    const [label, bg, fg] = this.magClass(mag);
    const pill = $("predClass");
    pill.textContent = label + " earthquake";
    pill.style.background = bg; pill.style.color = fg;
    $("gaugeMarker").style.left = Math.min(mag / 8, 1) * 100 + "%";

    if (this.picked) {
      const e = this.picked;
      const delta = Math.abs(mag - e.magnitude);
      $("compareActual").hidden = false;
      $("actualLine").innerHTML =
        `${esc(e.place)} on ${dayFmt.format(e.time)} actually came in at <b>M ${e.magnitude.toFixed(1)}</b> ` +
        `(depth ${Math.round(e.depth_km)} km). The model missed by <span class="delta">${delta.toFixed(2)}</span>.`;
    }
  },

  async pickRealQuake() {
    if (!allQuakes.length) {
      try { allQuakes = (await loadData(false)).rows; } catch (err) { /* fall through */ }
    }
    if (!allQuakes.length || !eqModel) return;
    const e = allQuakes[Math.floor(Math.random() * allQuakes.length)];
    this.picked = e;
    $("pDepth").value = Math.min(700, Math.max(0, Math.round(e.depth_km)));
    $("pLat").value = e.latitude.toFixed(1);
    $("pLon").value = e.longitude.toFixed(1);
    $("pDepthOut").textContent = $("pDepth").value;
    $("pLatOut").textContent = e.latitude.toFixed(1);
    $("pLonOut").textContent = e.longitude.toFixed(1);

    const col = eqModel.regionMap[e.region];
    const nFreq = eqModel.meta.frequent_regions.length;
    $("pRegion").value = col != null && col < nFreq ? e.region : col != null ? "Chile" : "__unknown__";

    $("pickedNote").hidden = false;
    $("pickedNote").innerHTML =
      `Picked from the dataset: <b>M ${e.magnitude.toFixed(1)}</b>, ${esc(e.place)} (${whenFmt.format(e.time)} UTC).`;
    this.update();
  },

  reset() {
    this.picked = null;
    $("pDepth").value = 10; $("pLat").value = 38.8; $("pLon").value = -122.8;
    $("pDepthOut").textContent = "10"; $("pLatOut").textContent = "38.8"; $("pLonOut").textContent = "-122.8";
    $("pRegion").value = "CA";
    $("pickedNote").hidden = true;
    $("compareActual").hidden = true;
    this.update();
  },

  renderMetrics() {
    const m = eqModel.meta;
    const chips = [
      [m.test_mae.toFixed(2), "Test MAE"],
      [m.test_r2.toFixed(2), "Test R\u00b2"],
      [m.test_rmse.toFixed(2), "Test RMSE"],
      [m.cv_mae.toFixed(2), "CV MAE"],
    ];
    $("metrics").innerHTML = chips.map(([v, t]) =>
      `<div class="metric"><span class="metric-v">${v}</span><span class="metric-t">${t}</span></div>`).join("");
    $("predNote").textContent =
      `The model's average miss on the held-out test set is \u00b1${m.test_mae.toFixed(2)} magnitude units (MAE), ` +
      `so treat anything smaller than half a unit as a tie.`;
  },

  renderMlCharts() {
    // feature importances - what the forest leans on
    const imp = eqModel.importances.slice(0, 8);
    makeChart("cImp", {
      type: "bar",
      data: {
        labels: imp.map((r) => r[0]),
        datasets: [{
          data: imp.map((r) => r[1]),
          backgroundColor: imp.map((r) => (r[0].startsWith("Region") ? "#c4a24b" : "#2f6f8f")),
        }],
      },
      options: { ...axes("Share of the prediction", ""), indexAxis: "y" },
    });

    // predicted vs actual on the held-out test set
    const pts = eqModel.evalSample.map((r) => ({ x: r.a, y: r.p, r }));
    makeChart("cPred", {
      type: "scatter",
      data: {
        datasets: [
          { data: [{ x: 0, y: 0 }, { x: 8, y: 8 }], type: "line", borderColor: "#c4243b", borderWidth: 1.5, borderDash: [6, 4], pointRadius: 0, fill: false, label: "perfect" },
          { data: pts, backgroundColor: "rgba(47,111,143,.55)", pointRadius: 3, pointHoverRadius: 5, label: "test earthquakes" },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => {
            const r = ctx.raw.r;
            return r ? `actual M ${r.a.toFixed(1)} - guessed M ${r.p.toFixed(1)}` : "";
          } } },
        },
        scales: {
          x: { min: 0, max: 8, title: { display: true, text: "Actual magnitude" } },
          y: { min: 0, max: 8, title: { display: true, text: "Predicted magnitude" } },
        },
      },
    });
  },
};

// ---------- events ----------
document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

let timer;
const later = () => { clearTimeout(timer); timer = setTimeout(render, 150); };
$("minMag").addEventListener("input", later);
$("search").addEventListener("input", later);
$("onlyTsunami").addEventListener("change", () => renderTable(currentQuakes()));
$("reload").addEventListener("click", () => start(true));
window.addEventListener("resize", () => { const list = currentQuakes(); if (list.length) drawTrace(list); });

// ---------- start up ----------
async function start(forceLive) {
  $("status").textContent = "Loading earthquake data…";
  try {
    const { rows, label } = await loadData(forceLive);
    allQuakes = rows;
    $("status").textContent = "Data source: " + label;
    render();
  } catch (err) {
    $("status").textContent = "Could not load the data (" + err.message + "). Check your connection, then press Reload live data.";
  }
}

start(false);

// The model file is a few MB, so it downloads quietly in the background; the
// dashboard (and its "Model guess" column) does not wait for it.
EQML.load(MODEL_URL).then((m) => { eqModel = m; renderTable(currentQuakes()); }).catch(() => {});

showTab(TABS.includes(openingTab) ? openingTab : "dashboard");
