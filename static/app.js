const state = {
  city: "almaty",
  profile: "asthma",
  meta: null,
  forecast: null,
  requestId: 0,
};

const cityEl = document.getElementById("city");
const profilesEl = document.getElementById("profiles");

function fmtPct(x) {
  return `${(x * 100).toFixed(1)}%`;
}

function renderMeta() {
  cityEl.innerHTML = state.meta.cities
    .map((c) => `<option value="${c.id}">${c.name}, ${c.country}</option>`)
    .join("");
  cityEl.value = state.city;
  profilesEl.innerHTML = state.meta.profiles
    .map(
      (p) =>
        `<button class="chip${p.id === state.profile ? " active" : ""}" data-profile="${p.id}">${p.label}</button>`
    )
    .join("");
  const city = state.meta.cities.find((c) => c.id === state.city);
  document.getElementById("city-blurb").textContent = city ? city.blurb : "";
  const profile = state.meta.profiles.find((p) => p.id === state.profile);
  document.getElementById("profile-hint").textContent = profile ? profile.who : "";
}

function renderWindows(el, windows, emptyText) {
  if (!windows.length) {
    el.innerHTML = `<p class="empty">${emptyText}</p>`;
    return;
  }
  el.innerHTML = windows
    .map(
      (w) => `<div class="window">
        <strong>${w.start_label} to ${w.end_label}</strong>
        <span>${w.hours} hours · mean ${w.mean_pm25} µg/m³ · upper up to ${w.max_upper}</span>
      </div>`
    )
    .join("");
}

function drawChart(forecast) {
  const canvas = document.getElementById("chart");
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 1100;
  const cssH = 380;
  canvas.width = cssW * dpr;
  canvas.height = cssH * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const hours = forecast.hours;
  const pad = { l: 46, r: 16, t: 16, b: 36 };
  const w = cssW - pad.l - pad.r;
  const h = cssH - pad.t - pad.b;
  const ymax = Math.max(
    20,
    forecast.profile.threshold * 1.8,
    ...hours.map((x) => x.upper)
  );
  const xAt = (i) => pad.l + (i / (hours.length - 1)) * w;
  const yAt = (v) => pad.t + h - (v / ymax) * h;

  ctx.strokeStyle = "rgba(16,22,28,0.08)";
  ctx.fillStyle = "#5c675f";
  ctx.font = "12px sans-serif";
  for (let g = 0; g <= 4; g++) {
    const val = (ymax * g) / 4;
    const y = yAt(val);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + w, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(0), 8, y + 4);
  }

  ctx.beginPath();
  hours.forEach((pt, i) => {
    const x = xAt(i);
    const y = yAt(pt.upper);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  for (let i = hours.length - 1; i >= 0; i--) {
    ctx.lineTo(xAt(i), yAt(hours[i].lower));
  }
  ctx.closePath();
  ctx.fillStyle = "rgba(29, 78, 107, 0.20)";
  ctx.fill();

  ctx.beginPath();
  hours.forEach((pt, i) => {
    const x = xAt(i);
    const y = yAt(pt.pm25);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#1d4e6b";
  ctx.lineWidth = 2.4;
  ctx.stroke();

  const ty = yAt(forecast.profile.threshold);
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = "#d9842b";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(pad.l, ty);
  ctx.lineTo(pad.l + w, ty);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#5c675f";
  hours.forEach((pt, i) => {
    if (i % 3 !== 0) return;
    ctx.fillText(pt.label, xAt(i) - 12, cssH - 12);
  });
}

function renderForecast() {
  const f = state.forecast;
  document.getElementById("current-pm").textContent = f.current.pm25.toFixed(1);
  const band = document.getElementById("current-band");
  band.textContent = f.current.band.label;
  band.className = `band ${f.current.band.tone}`;
  const wx = f.current.weather;
  document.getElementById("weather").innerHTML = `
    <div><dt>Temperature</dt><dd>${wx.temperature_2m ?? "--"} °C</dd></div>
    <div><dt>Wind</dt><dd>${wx.wind_speed_10m ?? "--"} km/h</dd></div>
    <div><dt>Mixing height</dt><dd>${wx.boundary_layer_height ?? "--"} m</dd></div>
    <div><dt>Inversion (180 m)</dt><dd>${wx.inversion_180 ?? "--"} °C</dd></div>
  `;
  const sourceMap = {
    live: "",
    fallback: "Weather note: live forecast API unavailable, so recent Open-Meteo weather was carried forward.",
    "live-cache": "Weather note: using a cached Open-Meteo snapshot from the build.",
    "history-cache": "Weather note: using bundled historical cache.",
  };
  const note = sourceMap[f.source] || "";
  document.getElementById("source").textContent = note;
  renderWindows(
    document.getElementById("outdoor-windows"),
    f.outdoor_windows,
    "No two-hour outdoor window stays near your line. Use the least-bad hours on the chart."
  );
  renderWindows(
    document.getElementById("vent-windows"),
    f.ventilation_windows,
    "No clear ventilation window under your line in the next 24 hours."
  );
  document.getElementById("explanation").textContent = f.explanation;
  document.getElementById("disclaimer").textContent = f.disclaimer;
  const m = f.metrics;
  document.getElementById("metrics").innerHTML = `
    <div class="metric"><b>${m.model_mae.toFixed(2)}</b><span>Model MAE, µg/m³</span></div>
    <div class="metric"><b>${m.persistence_mae.toFixed(2)}</b><span>Persistence MAE, µg/m³</span></div>
    <div class="metric"><b>${fmtPct(m.coverage_conformal)}</b><span>Interval coverage on test</span></div>
    <div class="metric"><b>${m.mean_interval_width.toFixed(1)}</b><span>Mean interval width</span></div>
  `;
  document.getElementById("hour-strip").innerHTML = f.hours
    .map((h) => `<span class="${h.status}" title="${h.day_label}: ${h.pm25}"></span>`)
    .join("");
  drawChart(f);
}

function showLoading() {
  const city = state.meta?.cities.find((c) => c.id === state.city);
  const label = city ? city.name : "this city";
  document.body.classList.add("is-loading");
  document.body.dataset.ready = "0";
  const banner = document.getElementById("loading-banner");
  banner.hidden = false;
  banner.textContent = `Loading forecast for ${label}...`;
  document.getElementById("current-pm").textContent = "--";
  const band = document.getElementById("current-band");
  band.textContent = "Loading";
  band.className = "band";
  document.getElementById("weather").innerHTML = "";
  document.getElementById("source").textContent = "";
  document.getElementById("outdoor-windows").innerHTML = `<p class="empty">Loading windows...</p>`;
  document.getElementById("vent-windows").innerHTML = "";
  document.getElementById("explanation").textContent = `Loading forecast for ${label}...`;
  document.getElementById("hour-strip").innerHTML = "";
  const canvas = document.getElementById("chart");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function hideLoading() {
  document.body.classList.remove("is-loading");
  document.body.dataset.ready = "1";
  document.getElementById("loading-banner").hidden = true;
}

async function loadForecast() {
  const requestId = ++state.requestId;
  showLoading();
  const res = await fetch(`/api/forecast?city=${state.city}&profile=${state.profile}`);
  const data = await res.json();
  if (requestId !== state.requestId) return;
  if (!res.ok) {
    hideLoading();
    document.getElementById("explanation").textContent = data.error || "Forecast failed.";
    return;
  }
  state.forecast = data;
  renderForecast();
  hideLoading();
}

async function boot() {
  const res = await fetch("/api/meta");
  state.meta = await res.json();
  renderMeta();
  cityEl.addEventListener("change", () => {
    state.city = cityEl.value;
    renderMeta();
    loadForecast();
  });
  profilesEl.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-profile]");
    if (!btn) return;
    state.profile = btn.dataset.profile;
    renderMeta();
    loadForecast();
  });
  window.addEventListener("resize", () => {
    if (state.forecast) drawChart(state.forecast);
  });
  await loadForecast();
}

boot();
