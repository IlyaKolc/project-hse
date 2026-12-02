const state = {
  tickers: [],
  horizons: [5],
  selectedTicker: "SBER",
  horizon: 5,
  days: 180,
  isLoading: false,
  cache: new Map(),
  abortController: null,
};

let chart = null;
let priceSeries = null;
let midSeries = null;
let highSeries = null;
let lowSeries = null;

function initChart() {
  const container = document.getElementById("chart-container");

  chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: container.clientHeight,
    layout: {
      background: { type: "solid", color: "#121722" },
      textColor: "#8b949e",
    },
    grid: {
      vertLines: { color: "#1c2434" },
      horzLines: { color: "#1c2434" },
    },
    crosshair: {
      mode: LightweightCharts.CrosshairMode.Normal,
    },
    rightPriceScale: {
      borderColor: "#1f283a",
    },
    timeScale: {
      borderColor: "#1f283a",
      timeVisible: false,
    },
  });

  priceSeries = chart.addAreaSeries({
    lineColor: "#3b82f6",
    topColor: "rgba(59, 130, 246, 0.28)",
    bottomColor: "rgba(59, 130, 246, 0.02)",
    lineWidth: 2,
    title: "Цена закрытия",
  });

  highSeries = chart.addLineSeries({
    color: "#00d084",
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    title: "Верх коридора",
  });

  midSeries = chart.addLineSeries({
    color: "#f59e0b",
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Dotted,
    title: "Центр коридора",
  });

  lowSeries = chart.addLineSeries({
    color: "#ff4d4f",
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    title: "Низ коридора",
  });

  const resizeObserver = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) {
        chart.applyOptions({ width, height });
      }
    }
  });
  resizeObserver.observe(container);
}

function setControlsLocked(locked) {
  state.isLoading = locked;
  const refreshBtn = document.getElementById("btn-refresh");
  refreshBtn.disabled = locked;
  refreshBtn.textContent = locked ? "Расчёт..." : "Обновить с MOEX";

  document.querySelectorAll(".btn-chip").forEach((btn) => {
    btn.disabled = locked;
  });
}

function showError(message) {
  const banner = document.getElementById("status-banner");
  if (!message) {
    banner.classList.add("hidden");
    banner.textContent = "";
    return;
  }
  banner.textContent = message;
  banner.classList.remove("hidden");
}

function renderHorizons() {
  const group = document.getElementById("horizon-group");
  const buttonsHtml = state.horizons
    .map(
      (h) => `
      <button class="btn-chip ${h === state.horizon ? "active" : ""}" data-horizon="${h}">
        ${h}Д
      </button>
    `
    )
    .join("");
  group.innerHTML = `<span class="control-label">Горизонт:</span>${buttonsHtml}`;
}

function renderTickerList(filterText = "") {
  const listEl = document.getElementById("ticker-list");
  const query = filterText.trim().toUpperCase();

  const filtered = state.tickers.filter(
    (item) =>
      item.ticker.includes(query) ||
      item.name.toUpperCase().includes(query)
  );

  listEl.innerHTML = filtered
    .map(
      (item) => `
      <button
        type="button"
        class="ticker-item ${item.ticker === state.selectedTicker ? "active" : ""}"
        data-ticker="${item.ticker}"
      >
        <span class="ticker-code">${item.ticker}</span>
        <span class="ticker-name">${item.name}</span>
      </button>
    `
    )
    .join("");
}

function formatSignedPct(val) {
  const pct = (val * 100).toFixed(1);
  return val > 0 ? `+${pct}%` : `${pct}%`;
}

function renderData(data) {
  const vCard = document.getElementById("verdict-card");
  const tone = data.verdict?.tone || "warn";
  vCard.className = `verdict-card tone-${tone}`;

  const badgeMap = { up: "РОСТ", down: "СНИЖЕНИЕ", warn: "НЕЙТРАЛЬНО" };
  document.getElementById("verdict-badge").textContent = badgeMap[tone] || "АНАЛИЗ";
  document.getElementById("verdict-title").textContent = data.verdict?.title || "—";
  document.getElementById("verdict-text").textContent = data.verdict?.text || "";

  document.getElementById("kpi-ticker").textContent = data.ticker;
  document.getElementById("kpi-name").textContent = data.name;
  document.getElementById("kpi-price").textContent = `${data.price.toFixed(2)} ₽`;
  document.getElementById("kpi-date").textContent = `Свеча: ${formatDate(data.date)} (обн. ${data.updated_at})`;

  const probEl = document.getElementById("kpi-prob");
  probEl.textContent = `${Math.round(data.prob * 100)}%`;
  probEl.className = `kpi-value ${
    tone === "up" ? "text-green" : tone === "down" ? "text-red" : "text-amber"
  }`;
  document.getElementById("kpi-threshold").textContent = `Порог модели: ${Math.round(
    data.threshold * 100
  )}%`;

  document.getElementById("kpi-corridor").textContent = `${formatSignedPct(
    data.low
  )} … ${formatSignedPct(data.high)}`;
  document.getElementById("kpi-median").textContent = `Центр за ${data.days} дн.: ${formatSignedPct(
    data.median
  )}`;

  document.getElementById(
    "chart-title"
  ).textContent = `${data.ticker} (${data.name}) — котировки и прогноз на ${data.days} дн.`;

  priceSeries.setData(data.history || []);
  highSeries.setData(data.corridor?.high || []);
  midSeries.setData(data.corridor?.mid || []);
  lowSeries.setData(data.corridor?.low || []);
  chart.timeScale().fitContent();

  const driversEl = document.getElementById("drivers-list");
  const drivers = data.drivers || [];
  if (drivers.length === 0) {
    driversEl.innerHTML = `<div class="metric-row"><span>Нет данных по факторам</span><span>—</span></div>`;
  } else {
    const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.value)), 0.01);
    driversEl.innerHTML = drivers
      .map((d) => {
        const isPos = d.value > 0;
        const isNeg = d.value < 0;
        const colorClass = isPos ? "text-green" : isNeg ? "text-red" : "";
        const barColor = isPos ? "#00d084" : isNeg ? "#ff4d4f" : "#8b949e";
        const widthPct = Math.min(100, Math.round((Math.abs(d.value) / maxAbs) * 100));
        return `
          <div class="driver-row">
            <div class="driver-top">
              <span class="driver-label">${d.label}</span>
              <span class="driver-val ${colorClass}">${d.text}</span>
            </div>
            <div class="driver-bar-track">
              <div class="driver-bar-fill" style="width:${widthPct}%;background:${barColor};"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  const factsEl = document.getElementById("facts-grid");
  factsEl.innerHTML = (data.facts || [])
    .map((f) => {
      const cls = f.tone === "up" ? "text-green" : f.tone === "down" ? "text-red" : "";
      return `
        <div class="metric-row">
          <span>${f.label}</span>
          <span class="${cls}">${f.value}</span>
        </div>
      `;
    })
    .join("");

  const metricsEl = document.getElementById("model-metrics-grid");
  const entries = Object.entries(data.metrics || {});
  if (entries.length === 0) {
    metricsEl.innerHTML = `<div class="metric-row"><span>Покрытие коридора</span><span>${
      data.coverage ? Math.round(data.coverage * 100) + "%" : "80%"
    }</span></div>`;
  } else {
    metricsEl.innerHTML = entries
      .slice(0, 6)
      .map(
        ([k, v]) => `
        <div class="metric-row">
          <span>${k}</span>
          <span>${typeof v === "number" ? v.toFixed(4) : v}</span>
        </div>
      `
      )
      .join("");
  }
}

async function loadForecast(force = false) {
  const cacheKey = `${state.selectedTicker}:${state.horizon}:${state.days}`;
  showError(null);

  if (!force && state.cache.has(cacheKey)) {
    renderData(state.cache.get(cacheKey));
    return;
  }

  if (state.abortController) {
    state.abortController.abort();
  }
  state.abortController = new AbortController();
  setControlsLocked(true);

  try {
    const url = `/api/forecast/${encodeURIComponent(
      state.selectedTicker
    )}?horizon=${state.horizon}&days=${state.days}&force=${force}`;

    const res = await fetch(url, { signal: state.abortController.signal });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Ошибка сервера (${res.status})`);
    }

    const data = await res.json();
    state.cache.set(cacheKey, data);

    if (!state.tickers.some((t) => t.ticker === data.ticker)) {
      state.tickers.unshift({ ticker: data.ticker, name: data.name });
      renderTickerList(document.getElementById("ticker-search").value);
    }

    renderData(data);
  } catch (err) {
    if (err.name !== "AbortError") {
      showError(err.message || "Не удалось получить данные от сервера");
    }
  } finally {
    setControlsLocked(false);
  }
}

function bindEvents() {
  document.getElementById("ticker-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".ticker-item");
    if (!btn) return;
    state.selectedTicker = btn.dataset.ticker;
    renderTickerList(document.getElementById("ticker-search").value);
    loadForecast(false);
  });

  document.getElementById("ticker-search").addEventListener("input", (e) => {
    renderTickerList(e.target.value);
  });

  document.getElementById("custom-ticker-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const raw = document.getElementById("ticker-search").value.trim().toUpperCase();
    if (!raw || state.isLoading) return;
    state.selectedTicker = raw;
    renderTickerList(raw);
    loadForecast(false);
  });

  document.getElementById("horizon-group").addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-chip");
    if (!btn || state.isLoading) return;
    state.horizon = Number(btn.dataset.horizon);
    renderHorizons();
    loadForecast(false);
  });

  document.getElementById("days-group").addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-chip");
    if (!btn || state.isLoading) return;
    document
      .querySelectorAll("#days-group .btn-chip")
      .forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.days = Number(btn.dataset.days);
    loadForecast(false);
  });

  document.getElementById("btn-reset-zoom").addEventListener("click", () => {
    if (chart) chart.timeScale().fitContent();
  });

  document.getElementById("btn-refresh").addEventListener("click", async () => {
    if (state.isLoading) return;
    showError(null);
    setControlsLocked(true);
    try {
      const res = await fetch("/api/refresh", { method: "POST" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Ошибка сервера (${res.status})`);
      }
      state.cache.clear();
    } catch (err) {
      showError(err.message || "Не удалось обновить данные с MOEX");
      setControlsLocked(false);
      return;
    }
    setControlsLocked(false);
    loadForecast(false);
  });

  document.getElementById("toggle-corridor").addEventListener("change", (e) => {
    const visible = e.target.checked;
    highSeries.applyOptions({ visible });
    midSeries.applyOptions({ visible });
    lowSeries.applyOptions({ visible });
  });
}

function formatDateTime(isoStr) {
  if (!isoStr) return '';
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return isoStr;
  return d.toLocaleString('ru-RU', { day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' });
}
function formatDate(dateStr) {
  if (!dateStr) return '';
  const parts = String(dateStr).slice(0, 10).split('-');
  return parts.length === 3 ? parts[2] + '.' + parts[1] + '.' + parts[0] : dateStr;
}

async function bootstrap() {
  initChart();
  bindEvents();

  try {
    const res = await fetch("/api/meta");
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Ошибка инициализации модели");
    }

    const meta = await res.json();
    state.tickers = meta.tickers || [];
    state.horizons = meta.horizons || [5];
    state.horizon = meta.default_horizon || state.horizons[0];

    if (state.tickers.length > 0 && !state.tickers.some((t) => t.ticker === state.selectedTicker)) {
      state.selectedTicker = state.tickers[0].ticker;
    }

    const infoParts = [];
    if (meta.trained_at) infoParts.push(`Обучена: ${formatDateTime(meta.trained_at)}`);
    if (meta.date_to) infoParts.push(`Данные до: ${formatDate(meta.date_to)}`);
    document.getElementById("model-info").textContent =
      infoParts.join(" · ") || "Модель LightGBM загружена";

    renderHorizons();
    renderTickerList();
    await loadForecast(false);
  } catch (err) {
    showError(err.message || "Сервер недоступен. Запустите uvicorn server:app");
  }
}

bootstrap();