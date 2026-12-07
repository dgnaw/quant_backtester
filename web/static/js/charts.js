/**
 * TradingView Lightweight Charts wrappers for OLED Dark Mode Quant Terminal.
 */

const BASE_CHART_OPTS = {
  layout: {
    background: { type: "solid", color: "#060B19" },
    textColor: "#94A3B8",
    fontFamily: "'Fira Code', monospace",
    fontSize: 11,
  },
  grid: {
    vertLines: { color: "rgba(51, 65, 85, 0.25)" },
    horzLines: { color: "rgba(51, 65, 85, 0.25)" },
  },
  crosshair: {
    mode: 0,
    vertLine: { color: "rgba(56, 189, 248, 0.55)", labelBackgroundColor: "#0F172A" },
    horzLine: { color: "rgba(56, 189, 248, 0.55)", labelBackgroundColor: "#0F172A" },
  },
  rightPriceScale: {
    borderColor: "rgba(51, 65, 85, 0.55)",
  },
  timeScale: {
    borderColor: "rgba(51, 65, 85, 0.55)",
    timeVisible: true,
    secondsVisible: false,
  },
};

const REGIME_COLORS = {
  BULL_LOW_VOL: "rgba(34, 197, 94, 0.34)",
  BULL_HIGH_VOL: "rgba(16, 185, 129, 0.50)",
  BULL: "rgba(34, 197, 94, 0.38)",
  BEAR_LOW_VOL: "rgba(239, 68, 68, 0.32)",
  BEAR_HIGH_VOL: "rgba(220, 38, 38, 0.52)",
  BEAR: "rgba(239, 68, 68, 0.38)",
  SIDEWAYS_LOW_VOL: "rgba(245, 158, 11, 0.28)",
  SIDEWAYS_HIGH_VOL: "rgba(245, 158, 11, 0.45)",
  SIDEWAYS: "rgba(245, 158, 11, 0.32)",
};

function ensureLwc() {
  if (!window.LightweightCharts) {
    throw new Error("TradingView LightweightCharts chưa sẵn sàng.");
  }
  return window.LightweightCharts;
}

export function attachResizeObserver(container, chart) {
  if (!container || !chart) return () => {};
  const ro = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) {
        chart.applyOptions({ width: Math.floor(width), height: Math.floor(height) });
      }
    }
  });
  ro.observe(container);
  return () => {
    ro.disconnect();
    chart.remove();
  };
}

/**
 * Render OHLC Candlestick + Volume + Trade Entry/Exit markers + optional Regime ribbon.
 */
export function renderOhlcChart(container, { candles = [], markers = [], regimeSeries = null }) {
  container.innerHTML = "";
  const LWC = ensureLwc();
  const chart = LWC.createChart(container, {
    ...BASE_CHART_OPTS,
    width: container.clientWidth || 720,
    height: container.clientHeight || 360,
  });

  const candleSeries = chart.addCandlestickSeries({
    upColor: "#26A69A",
    downColor: "#EF5350",
    borderVisible: false,
    wickUpColor: "#26A69A",
    wickDownColor: "#EF5350",
  });
  candleSeries.setData(
    candles.map((c) => ({
      time: c.time,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }))
  );

  if (markers && markers.length > 0) {
    candleSeries.setMarkers(markers);
  }

  // Volume or Regime Ribbon histogram at bottom 18%
  const histSeries = chart.addHistogramSeries({
    priceFormat: { type: "volume" },
    priceScaleId: "",
  });
  histSeries.priceScale().applyOptions({
    scaleMargins: { top: 0.82, bottom: 0 },
  });

  if (regimeSeries && regimeSeries.length > 0) {
    const regByTime = new Map(regimeSeries.map((r) => [r.time, r.stable_regime]));
    histSeries.setData(
      candles.map((c) => {
        const reg = regByTime.get(c.time) || "SIDEWAYS";
        return {
          time: c.time,
          value: 1,
          color: REGIME_COLORS[reg] || "rgba(148, 163, 184, 0.25)",
        };
      })
    );
  } else {
    histSeries.setData(
      candles.map((c) => ({
        time: c.time,
        value: c.volume,
        color: c.close >= c.open ? "rgba(38, 166, 154, 0.35)" : "rgba(239, 83, 80, 0.35)",
      }))
    );
  }

  chart.timeScale().fitContent();
  const dispose = attachResizeObserver(container, chart);
  return { chart, dispose };
}

/**
 * Render Equity Curve (Area) + Drawdown % (Line/Histogram) on dual scales.
 */
export function renderEquityDrawdownChart(container, { equitySeries = [], drawdownSeries = [] }) {
  container.innerHTML = "";
  const LWC = ensureLwc();
  const chart = LWC.createChart(container, {
    ...BASE_CHART_OPTS,
    width: container.clientWidth || 720,
    height: container.clientHeight || 220,
    leftPriceScale: {
      visible: true,
      borderColor: "rgba(51, 65, 85, 0.55)",
    },
  });

  const eqArea = chart.addAreaSeries({
    lineColor: "#22C55E",
    topColor: "rgba(34, 197, 94, 0.28)",
    bottomColor: "rgba(34, 197, 94, 0.01)",
    lineWidth: 2,
    priceScaleId: "right",
  });
  eqArea.setData(equitySeries);

  if (drawdownSeries && drawdownSeries.length > 0) {
    const ddArea = chart.addAreaSeries({
      lineColor: "#EF4444",
      topColor: "rgba(239, 68, 68, 0.02)",
      bottomColor: "rgba(239, 68, 68, 0.25)",
      lineWidth: 1.5,
      priceScaleId: "left",
    });
    ddArea.setData(drawdownSeries);
  }

  chart.timeScale().fitContent();
  const dispose = attachResizeObserver(container, chart);
  return { chart, dispose };
}

export function bindZoomControls(toolbarEl, chartOrWrap) {
  const chart =
    chartOrWrap && typeof chartOrWrap.timeScale === "function"
      ? chartOrWrap
      : chartOrWrap && typeof chartOrWrap.chart?.timeScale === "function"
        ? chartOrWrap.chart
        : null;
  if (!toolbarEl || !chart) return;
  const ts = chart.timeScale();
  const zoomIn = toolbarEl.querySelector("[data-zoom='in']");
  const zoomOut = toolbarEl.querySelector("[data-zoom='out']");
  const reset = toolbarEl.querySelector("[data-zoom='reset']");

  const stepZoom = (factor) => {
    const range = ts.getVisibleLogicalRange();
    if (!range) return;
    const center = (range.from + range.to) / 2;
    const half = ((range.to - range.from) / 2) * factor;
    ts.setVisibleLogicalRange({ from: center - half, to: center + half });
  };

  if (zoomIn) zoomIn.onclick = () => stepZoom(0.75);
  if (zoomOut) zoomOut.onclick = () => stepZoom(1.33);
  if (reset) reset.onclick = () => ts.fitContent();
}
