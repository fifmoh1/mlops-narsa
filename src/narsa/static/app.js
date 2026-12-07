/* Interface de prévision NARSA — JavaScript natif, sans dépendance.
   Consomme uniquement les endpoints publics de l'API FastAPI. */

const nf = new Intl.NumberFormat("fr-FR");
const COLORS = { voitures_tourisme: "#0ea5e9", vehicules_utilitaires: "#14b8a6", motocyclettes: "#f59e0b" };
const fmt = (n) => nf.format(Math.round(n));
const pct = (n) => `${n > 0 ? "+" : ""}${n.toFixed(1).replace(".", ",")} %`;

const state = { meta: null, series: null, year: null, region: "", center: "" };

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} -> ${response.status}`);
  return response.json();
}

/* ---------------- Badge modèle ---------------- */
function renderModelBadge(model) {
  const badge = document.getElementById("model-badge");
  const text = document.getElementById("model-badge-text");
  const isRegistry = model.source === "registry";
  badge.classList.toggle("is-fallback", !isRegistry);
  text.textContent = isRegistry
    ? `v${model.loaded_version} · registre MLflow`
    : "mode persistance (registre indisponible)";
  badge.title = isRegistry
    ? `Modèle « ${model.champion} » chargé depuis le registre (alias champion)`
    : "Le registre MLflow est injoignable : l'API sert un modèle de persistance.";
  document.getElementById("footer-version").textContent =
    `MLOps NARSA · modèle ${model.champion || "n/a"} · WMAPE ${model.wmape ? model.wmape.toFixed(2) + " %" : "n/a"}`;
}

/* ---------------- KPI ---------------- */
function renderKpis(model, series, anomalies) {
  const lastObserved = series.years[series.years.length - 1];
  const observedTotal = Object.values(series.observed).reduce(
    (sum, values) => sum + values[values.length - 1], 0);
  const forecastTotal = Object.values(series.forecast).reduce((a, b) => a + b, 0);
  const change = ((forecastTotal - observedTotal) / observedTotal) * 100;

  document.getElementById("kpi-year").textContent = series.forecast_year;
  document.getElementById("kpi-total").textContent = fmt(forecastTotal);

  const changeEl = document.getElementById("kpi-change");
  changeEl.textContent = pct(change);
  changeEl.className = `kpi-value ${change < 0 ? "is-down" : "is-up"}`;

  document.getElementById("kpi-anomalies").textContent = anomalies.count;
  document.getElementById("kpi-anomalies-hint").textContent =
    anomalies.evaluated ? `sur ${anomalies.evaluated} observations (2023)` : "centres hors intervalle";

  const wmape = document.getElementById("kpi-wmape");
  wmape.textContent = model.wmape ? `${model.wmape.toFixed(1).replace(".", ",")} %` : "—";
  const coverage = model.coverage && model.coverage["95"];
  document.getElementById("kpi-wmape-hint").textContent = coverage
    ? `WMAPE · couverture 95 % : ${Math.round(coverage * 100)} %`
    : "erreur moyenne pondérée";

  document.getElementById("chart-forecast-year").textContent = series.forecast_year;
}

/* ---------------- Histogramme SVG ---------------- */
function renderChart(series) {
  const svg = document.getElementById("chart");
  const categories = Object.keys(series.observed);
  const years = series.years;
  const forecastYear = series.forecast_year;
  const labels = [...years.map(String), String(forecastYear)];

  const width = 760, height = 320;
  const margin = { top: 18, right: 12, bottom: 34, left: 58 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const values = [];
  categories.forEach((key) => values.push(...series.observed[key]));
  categories.forEach((key) => values.push(series.forecast[key] || 0));
  const maxValue = Math.max(...values, 1);
  const step = Math.max(1000, Math.ceil(maxValue / 4 / 1000) * 1000);
  const tick = step;

  const groupW = plotW / labels.length;
  const barW = Math.min(26, (groupW - 14) / categories.length);
  const y = (value) => margin.top + plotH - (value / (tick * 4)) * plotH;

  let svgContent = "";

  for (let i = 0; i <= 4; i += 1) {
    const value = tick * i;
    const yy = y(value);
    svgContent += `<line class="chart-axis" x1="${margin.left}" y1="${yy}" x2="${width - margin.right}" y2="${yy}"/>`;
    svgContent += `<text class="chart-label" x="${margin.left - 8}" y="${yy + 4}" text-anchor="end">${fmt(value / 1000)}k</text>`;
  }

  labels.forEach((label, groupIndex) => {
    const groupX = margin.left + groupIndex * groupW;
    const isForecast = groupIndex === labels.length - 1;
    const seriesIndex = groupIndex < years.length ? groupIndex : null;

    categories.forEach((key, catIndex) => {
      const value = isForecast ? (series.forecast[key] || 0) : series.observed[key][seriesIndex];
      const barH = Math.max(0, margin.top + plotH - y(value));
      const x = groupX + (groupW - barW * categories.length) / 2 + catIndex * barW;
      const cls = isForecast ? "chart-bar chart-forecast" : "chart-bar";
      const fill = COLORS[key] || "#64748b";
      const dash = isForecast ? `stroke="${fill}"` : "";
      svgContent += `<rect class="${cls}" x="${x}" y="${y(value)}" width="${barW - 2}" height="${barH}" rx="3" fill="${fill}" ${dash}><title>${label} — ${series.categories[key] || key} : ${fmt(value)}</title></rect>`;
    });

    const axisColor = isForecast ? "#0ea5e9" : "#64748b";
    const weight = isForecast ? 700 : 400;
    svgContent += `<text class="chart-label" x="${groupX + groupW / 2}" y="${height - 12}" text-anchor="middle" fill="${axisColor}" font-weight="${weight}">${label}${isForecast ? " (prév.)" : ""}</text>`;
  });

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svg.innerHTML = svgContent;

  document.getElementById("legend").innerHTML = categories
    .map((key) => `<li><span class="swatch" style="background:${COLORS[key] || "#64748b"}"></span>${series.categories[key] || key}</li>`)
    .join("");
}

/* ---------------- Contrôles ---------------- */
function fillSelect(select, options, value, labelFor) {
  select.innerHTML = options
    .map((option) => `<option value="${option.value}">${labelFor(option)}</option>`)
    .join("");
  if (value !== undefined) select.value = value;
}

function setupControls(meta) {
  const yearSelect = document.getElementById("select-year");
  const regionSelect = document.getElementById("select-region");
  const centerSelect = document.getElementById("select-center");

  fillSelect(yearSelect, meta.forecast_years.map((year) => ({ value: year })), String(meta.forecast_years[0]), (o) => o.value);
  fillSelect(regionSelect, [{ value: "", label: "Toutes les régions" }, ...meta.regions.map((region) => ({ value: region, label: region }))], "", (o) => o.label);

  state.year = Number(yearSelect.value);
  state.region = "";

  const centersFor = (region) => meta.centers.filter((c) => !region || c.region === region);

  const refreshCenters = () => {
    const centers = centersFor(state.region);
    fillSelect(centerSelect, centers.map((c) => ({ value: c.center_key, label: c.center })), centers[0]?.center_key, (o) => o.label);
    state.center = centerSelect.value;
  };

  yearSelect.addEventListener("change", () => { state.year = Number(yearSelect.value); updatePrediction(); });
  regionSelect.addEventListener("change", () => { state.region = regionSelect.value; refreshCenters(); updatePrediction(); });
  centerSelect.addEventListener("change", () => { state.center = centerSelect.value; updatePrediction(); });

  refreshCenters();
}

/* ---------------- Cartes de prévision ---------------- */
async function updatePrediction() {
  const yearSelect = document.getElementById("select-year");
  const year = Number(yearSelect.value);
  if (year !== state.year) state.year = year;

  const container = document.getElementById("prediction-grid");
  container.innerHTML = '<p class="placeholder">Calcul…</p>';

  try {
    const data = await getJSON(`/api/forecast?year=${state.year}&center=${encodeURIComponent(state.center)}`);
    if (!data.rows.length) {
      container.innerHTML = '<p class="placeholder">Aucune prévision pour cette sélection.</p>';
      return;
    }

    container.innerHTML = data.rows
      .map((row) => {
        const max = Math.max(row.high_95, 1);
        const bandLeft = (row.low_95 / max) * 100;
        const bandWidth = Math.max(1, ((row.high_95 - row.low_95) / max) * 100);
        const pointLeft = Math.min(99, (row.prediction / max) * 100);
        return `
          <article class="pred-card">
            <div class="pred-head">
              <span class="pred-cat">${state.categories?.[row.category] || row.category}</span>
              <span class="pred-value">${fmt(row.prediction)}</span>
            </div>
            <div class="gauge">
              <div class="gauge-band" style="left:${bandLeft}%;width:${bandWidth}%"></div>
              <div class="gauge-point" style="left:${pointLeft}%"></div>
            </div>
            <p class="pred-interval">Intervalle 95 % : ${fmt(row.low_95)} – ${fmt(row.high_95)}</p>
            <p class="pred-interval">Référence ${state.year - 1} : ${fmt(row.registrations_lag1)}</p>
          </article>`;
      })
      .join("");
  } catch (error) {
    container.innerHTML = `<p class="placeholder">Erreur de chargement : ${error.message}</p>`;
  }
}

/* ---------------- Tableau des anomalies ---------------- */
function renderAnomalies(anomalies, meta) {
  const body = document.querySelector("#anomalies-table tbody");
  if (!anomalies.items.length) {
    body.innerHTML = '<tr><td colspan="5" class="placeholder">Aucune anomalie détectée.</td></tr>';
    return;
  }
  const labels = Object.fromEntries((meta?.categories || []).map((c) => [c.key, c.label]));
  body.innerHTML = anomalies.items
    .slice(0, 12)
    .map((item) => `
      <tr>
        <td>${item.center}</td>
        <td>${labels[item.category] || item.category}</td>
        <td>${fmt(item.observed)}</td>
        <td>${fmt(item.prediction)}</td>
        <td><span class="tag ${item.direction}">${pct(item.deviation_pct)}</span></td>
      </tr>`)
    .join("");
}

/* ---------------- Démarrage ---------------- */
async function boot() {
  try {
    const [meta, model, series, anomalies] = await Promise.all([
      getJSON("/api/meta"),
      getJSON("/api/model"),
      getJSON("/api/series"),
      getJSON("/api/anomalies"),
    ]);

    state.meta = meta;
    state.categories = Object.fromEntries(meta.categories.map((c) => [c.key, c.label]));
    state.series = series;

    renderModelBadge(model);
    renderKpis(model, series, anomalies);
    renderChart(series);
    setupControls(meta);
    renderAnomalies(anomalies, meta);

    document.getElementById("interval-note").textContent =
      model.calibration_n
        ? `Intervalles calibrés sur ${model.calibration_n} observations — couverture mesurée : 80 % → ${Math.round((model.coverage?.["80"] || 0) * 100)} %, 95 % → ${Math.round((model.coverage?.["95"] || 0) * 100)} %.`
        : "";
    document.getElementById("method-note").textContent = model.method || "";

    await updatePrediction();
  } catch (error) {
    document.getElementById("model-badge-text").textContent = "API indisponible";
    console.error(error);
  }
}

document.addEventListener("DOMContentLoaded", boot);
