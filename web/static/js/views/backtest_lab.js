/**
 * View 1: Single Backtest Lab
 */
import {
  apiPost,
  downloadTextFile,
  escHtml,
  fmtMoney,
  fmtNum,
  fmtPct,
  isAbortError,
  renderIcons,
  tradesToCsv,
} from "../api.js";
import { bindZoomControls, renderEquityDrawdownChart, renderOhlcChart } from "../charts.js";

export function mountBacktestLab(root, ctx) {
  const disposers = [];
  let lastResult = ctx.state.lastBacktest || null;

  const grouped = {};
  for (const s of ctx.state.strategies) {
    (grouped[s.family] = grouped[s.family] || []).push(s);
  }
  const activeStratName = ctx.state.selectedStrategy || ctx.state.strategies[0]?.name || "ema_trend";

  const stratOptionsHtml = Object.entries(grouped)
    .map(
      ([fam, items]) =>
        `<optgroup label="${escHtml(fam)}">${items
          .map(
            (s) =>
              `<option value="${escHtml(s.name)}" ${s.name === activeStratName ? "selected" : ""}>${escHtml(
                s.name
              )} — ${escHtml(s.subtitle)}</option>`
          )
          .join("")}</optgroup>`
    )
    .join("");

  root.innerHTML = `
    <div class="lab-grid">
      <section class="panel stack" aria-label="Cấu hình Backtest">
        <div class="panel-header">
          <h2 class="panel-title"><i data-lucide="sliders-horizontal"></i> Cấu Hình Chiến Lược</h2>
        </div>

        <div class="field">
          <label for="bt-strategy">Chiến lược (15 built-in)</label>
          <select id="bt-strategy" class="input-select">${stratOptionsHtml}</select>
        </div>

        <div id="bt-params-container" class="stack"></div>

        <div class="panel-header" style="margin-top:4px; margin-bottom:2px;">
          <h3 class="panel-title"><i data-lucide="shield-check"></i> Quản Trị Vốn &amp; Chi Phí</h3>
        </div>
        <div class="grid-2">
          <div class="field">
            <label for="bt-balance">Vốn ban đầu ($)</label>
            <input id="bt-balance" type="number" class="input-text" value="10000" min="100" step="500" />
          </div>
          <div class="field">
            <label for="bt-size">Tỷ trọng lệnh</label>
            <input id="bt-size" type="number" class="input-text" value="0.25" min="0.05" max="1" step="0.05" />
          </div>
          <div class="field">
            <label for="bt-sl">Stop Loss (%)</label>
            <input id="bt-sl" type="number" class="input-text" value="5" min="0" max="50" step="0.5" />
          </div>
          <div class="field">
            <label for="bt-tp">Take Profit (%)</label>
            <input id="bt-tp" type="number" class="input-text" value="12" min="0" max="100" step="0.5" />
          </div>
          <div class="field">
            <label for="bt-fee">Phí giao dịch (%)</label>
            <input id="bt-fee" type="number" class="input-text" value="0.05" min="0" max="1" step="0.01" />
          </div>
          <div class="field">
            <label for="bt-slip">Slippage (%)</label>
            <input id="bt-slip" type="number" class="input-text" value="0.02" min="0" max="1" step="0.01" />
          </div>
        </div>

        <label class="checkbox-row">
          <input id="bt-lookahead" type="checkbox" checked />
          <span>Chạy kiểm toán chống nhìn trước (Anti-Lookahead)</span>
        </label>

        <button type="button" id="bt-run-btn" class="btn btn-primary btn-full">
          <i data-lucide="play"></i>
          <span>Chạy Backtest</span>
        </button>

        <div class="grid-2">
          <button type="button" id="bt-stop-btn" class="btn btn-danger btn-full" disabled>
            <i data-lucide="square"></i>
            <span>Dừng Chạy</span>
          </button>
          <button type="button" id="bt-reset-btn" class="btn btn-secondary btn-full">
            <i data-lucide="rotate-ccw"></i>
            <span>Reset</span>
          </button>
        </div>
      </section>

      <section class="stack" aria-label="Kết quả Backtest">
        <div id="bt-kpi-strip" class="kpi-grid"></div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="candlestick-chart"></i> Biểu Đồ Giá OHLC &amp; Điểm Vào/Ra Lệnh</h2>
            <div class="chart-toolbar" id="bt-ohlc-toolbar">
              <span id="bt-lookahead-badge"></span>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="in" aria-label="Phóng to">+</button>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="out" aria-label="Thu nhỏ">-</button>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="reset">Reset</button>
            </div>
          </div>
          <div id="bt-ohlc-chart" class="chart-box">
            <div class="empty-state">
              <i data-lucide="line-chart"></i>
              <div>Nhấn <strong>Chạy Backtest</strong> (hoặc <kbd>Ctrl+Enter</kbd>) để hiển thị biểu đồ nến &amp; tín hiệu giao dịch.</div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="trending-up"></i> Đường Cong Vốn (Equity) &amp; Sụt Giảm (Drawdown %)</h2>
            <span class="label-xs">PHẢI: EQUITY ($) · TRÁI: DRAWDOWN (%)</span>
          </div>
          <div id="bt-eq-chart" class="chart-box chart-box-sm">
            <div class="empty-state">Chưa có dữ liệu Equity.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="list-ordered"></i> Nhật Ký Giao Dịch (Trade Log)</h2>
            <div class="row">
              <input id="bt-trade-filter" type="text" class="input-text" style="width:180px;" placeholder="Lọc LONG / SHORT / lý do..." />
              <button type="button" id="bt-export-csv" class="btn btn-secondary btn-sm" disabled>
                <i data-lucide="download"></i> Xuất CSV
              </button>
            </div>
          </div>
          <div id="bt-trades-wrap" class="table-wrap">
            <div class="empty-state">Chưa có giao dịch nào.</div>
          </div>
        </div>
      </section>
    </div>
  `;

  const stratSelect = root.querySelector("#bt-strategy");
  const paramsContainer = root.querySelector("#bt-params-container");
  const runBtn = root.querySelector("#bt-run-btn");
  const stopBtn = root.querySelector("#bt-stop-btn");
  const resetBtn = root.querySelector("#bt-reset-btn");
  const tradeFilter = root.querySelector("#bt-trade-filter");
  const exportCsvBtn = root.querySelector("#bt-export-csv");
  let activeController = null;

  function renderParamFields(stratName) {
    const meta = ctx.state.strategies.find((s) => s.name === stratName);
    if (!meta || !meta.parameters.length) {
      paramsContainer.innerHTML = `<div class="dataset-meta">Chiến lược này không có tham số tùy chỉnh.</div>`;
      return;
    }
    paramsContainer.innerHTML = `
      <div class="grid-2">
        ${meta.parameters
          .map((p) => {
            const id = `param-${p.name}`;
            if (p.type === "bool") {
              return `
                <label class="checkbox-row" style="grid-column: span 2;">
                  <input type="checkbox" id="${escHtml(id)}" data-param="${escHtml(p.name)}" data-ptype="bool" ${p.default ? "checked" : ""} />
                  <span>${escHtml(p.name)}</span>
                </label>
              `;
            }
            if (p.choices && p.choices.length) {
              return `
                <div class="field">
                  <label for="${escHtml(id)}" title="${escHtml(p.description)}">${escHtml(p.name)}</label>
                  <select id="${escHtml(id)}" class="input-select" data-param="${escHtml(p.name)}" data-ptype="${escHtml(p.type)}">
                    ${p.choices
                      .map(
                        (c) =>
                          `<option value="${escHtml(c)}" ${String(c) === String(p.default) ? "selected" : ""}>${escHtml(c)}</option>`
                      )
                      .join("")}
                  </select>
                </div>
              `;
            }
            const stepAttr = p.step != null ? `step="${p.step}"` : p.type === "float" ? 'step="0.01"' : 'step="1"';
            const minAttr = p.min != null ? `min="${p.min}"` : "";
            const maxAttr = p.max != null ? `max="${p.max}"` : "";
            return `
              <div class="field">
                <label for="${escHtml(id)}" title="${escHtml(p.description)}">${escHtml(p.name)}</label>
                <input
                  id="${escHtml(id)}"
                  type="${p.type === "str" ? "text" : "number"}"
                  class="input-text"
                  data-param="${escHtml(p.name)}"
                  data-ptype="${escHtml(p.type)}"
                  value="${escHtml(p.default ?? "")}"
                  ${minAttr} ${maxAttr} ${stepAttr}
                />
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  function collectParams() {
    const params = {};
    for (const el of paramsContainer.querySelectorAll("[data-param]")) {
      const name = el.dataset.param;
      const ptype = el.dataset.ptype;
      if (ptype === "bool") params[name] = el.checked;
      else if (ptype === "int") params[name] = parseInt(el.value, 10);
      else if (ptype === "float") params[name] = parseFloat(el.value);
      else params[name] = el.value;
    }
    return params;
  }

  function clearCharts() {
    while (disposers.length) {
      try {
        disposers.pop()();
      } catch (_) {}
    }
  }

  function renderTradesTable(trades, query = "") {
    const wrap = root.querySelector("#bt-trades-wrap");
    const q = query.trim().toLowerCase();
    const filtered = (trades || []).filter(
      (t) => !q || String(t.side).toLowerCase().includes(q) || String(t.exit_reason).toLowerCase().includes(q)
    );
    if (!filtered.length) {
      wrap.innerHTML = `<div class="empty-state">Không có lệnh khớp nào phù hợp bộ lọc.</div>`;
      return;
    }
    wrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Chiều</th>
            <th>Vào Lệnh</th>
            <th>Đóng Lệnh</th>
            <th>Giá Vào</th>
            <th>Giá Ra</th>
            <th>Net PnL</th>
            <th>Return %</th>
            <th>Lý Do</th>
          </tr>
        </thead>
        <tbody>
          ${filtered
            .map(
              (t) => `
            <tr>
              <td class="num">${t.trade_no}</td>
              <td><span class="badge ${t.side === "LONG" ? "badge-pass" : "badge-fail"}">${escHtml(t.side)}</span></td>
              <td class="num">${escHtml((t.entry_time || "").slice(0, 16).replace("T", " "))}</td>
              <td class="num">${escHtml((t.exit_time || "").slice(0, 16).replace("T", " "))}</td>
              <td class="num">${fmtNum(t.entry_price, 2)}</td>
              <td class="num">${fmtNum(t.exit_price, 2)}</td>
              <td class="num ${t.net_pnl >= 0 ? "pos" : "neg"}">${fmtMoney(t.net_pnl)}</td>
              <td class="num ${t.return_pct >= 0 ? "pos" : "neg"}">${fmtPct(t.return_pct)}</td>
              <td>${escHtml(t.exit_reason || "SIGNAL")}</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  function renderResult(data) {
    lastResult = data;
    ctx.state.lastBacktest = data;
    clearCharts();

    const m = data.metrics || {};
    const ret = Number(m.total_return_pct || 0);
    const dd = Math.abs(Number(m.max_drawdown_pct || 0));
    const sharpe = Number(m.sharpe_annual || 0);
    const pf = Number(m.profit_factor || 0);
    const wr = Number(m.win_rate_pct ?? m.win_rate ?? 0);
    const tradesCount = Number(m.total_trades ?? (data.trades || []).length);

    root.querySelector("#bt-kpi-strip").innerHTML = `
      <div class="kpi-card">
        <span class="kpi-label">Tổng Lợi Nhuận</span>
        <span class="kpi-value ${ret >= 0 ? "pos" : "neg"}">${fmtPct(ret)}</span>
        <span class="kpi-sub mono">${data.bars} nến · ${data.duration_ms}ms</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Sharpe Ratio (Năm)</span>
        <span class="kpi-value ${sharpe >= 1 ? "pos" : sharpe < 0 ? "neg" : ""}">${fmtNum(sharpe, 2)}</span>
        <span class="kpi-sub">Hiệu suất điều chỉnh rủi ro</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Max Drawdown</span>
        <span class="kpi-value neg">-${fmtNum(dd, 2)}%</span>
        <span class="kpi-sub">Mức sụt giảm đỉnh-đáy</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Profit Factor</span>
        <span class="kpi-value ${pf >= 1.2 ? "pos" : pf < 1 ? "neg" : "warn"}">${fmtNum(pf, 2)}</span>
        <span class="kpi-sub">Gross Profit / Gross Loss</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Win Rate</span>
        <span class="kpi-value info">${fmtNum(wr, 1)}%</span>
        <span class="kpi-sub mono">${tradesCount} lệnh đã đóng</span>
      </div>
    `;

    const la = data.lookahead_audit || {};
    const laBadge = root.querySelector("#bt-lookahead-badge");
    if (la.status === "PASS") {
      laBadge.innerHTML = `<span class="badge badge-pass"><i data-lucide="shield-check"></i> Anti-Lookahead: PASS</span>`;
    } else if (la.status === "FAIL") {
      laBadge.innerHTML = `<span class="badge badge-fail"><i data-lucide="shield-alert"></i> Anti-Lookahead: FAIL</span>`;
    } else if (la.status === "WARNING") {
      laBadge.innerHTML = `<span class="badge badge-warn"><i data-lucide="alert-triangle"></i> Lookahead: WARN</span>`;
    } else {
      laBadge.innerHTML = `<span class="badge badge-muted">Lookahead: OFF</span>`;
    }

    const ohlcRes = renderOhlcChart(root.querySelector("#bt-ohlc-chart"), {
      candles: data.candles,
      markers: data.markers,
    });
    disposers.push(ohlcRes.dispose);
    bindZoomControls(root.querySelector("#bt-ohlc-toolbar"), ohlcRes.chart);

    const eqRes = renderEquityDrawdownChart(root.querySelector("#bt-eq-chart"), {
      equitySeries: data.equity_series,
      drawdownSeries: data.drawdown_series,
    });
    disposers.push(eqRes.dispose);

    renderTradesTable(data.trades, tradeFilter.value);
    exportCsvBtn.disabled = !(data.trades && data.trades.length);
    renderIcons();
  }

  function stopRun(silent = false) {
    if (activeController) {
      activeController.abort();
      activeController = null;
      runBtn.disabled = false;
      stopBtn.disabled = true;
      ctx.setBusy(false);
      if (!silent) ctx.toast("Đã dừng chạy Backtest.", "info");
    }
  }

  function resetView() {
    stopRun(true);
    lastResult = null;
    ctx.state.lastBacktest = null;
    clearCharts();
    root.querySelector("#bt-balance").value = "10000";
    root.querySelector("#bt-size").value = "0.25";
    root.querySelector("#bt-sl").value = "5";
    root.querySelector("#bt-tp").value = "12";
    root.querySelector("#bt-fee").value = "0.05";
    root.querySelector("#bt-slip").value = "0.02";
    root.querySelector("#bt-lookahead").checked = true;
    tradeFilter.value = "";
    renderParamFields(stratSelect.value);
    root.querySelector("#bt-kpi-strip").innerHTML = "";
    root.querySelector("#bt-lookahead-badge").innerHTML = "";
    root.querySelector("#bt-ohlc-chart").innerHTML = `<div class="empty-state"><i data-lucide="line-chart"></i><div>Nhấn <strong>Chạy Backtest</strong> (hoặc <kbd>Ctrl+Enter</kbd>) để hiển thị biểu đồ nến &amp; tín hiệu giao dịch.</div></div>`;
    root.querySelector("#bt-eq-chart").innerHTML = `<div class="empty-state">Chưa có dữ liệu Equity.</div>`;
    root.querySelector("#bt-trades-wrap").innerHTML = `<div class="empty-state">Chưa có giao dịch nào.</div>`;
    exportCsvBtn.disabled = true;
    renderIcons();
    ctx.toast("Đã reset cấu hình & kết quả Backtest Lab về mặc định.", "info");
  }

  async function executeRun() {
    stopRun(true);
    const controller = new AbortController();
    activeController = controller;
    runBtn.disabled = true;
    stopBtn.disabled = false;
    ctx.setBusy(true, "Đang chạy Backtest...");
    try {
      const slPct = parseFloat(root.querySelector("#bt-sl").value) / 100.0;
      const tpPct = parseFloat(root.querySelector("#bt-tp").value) / 100.0;
      const payload = {
        dataset_id: ctx.state.datasetId,
        strategy_name: stratSelect.value,
        strategy_params: collectParams(),
        run_lookahead_audit: root.querySelector("#bt-lookahead").checked,
        engine_config: {
          initial_balance: parseFloat(root.querySelector("#bt-balance").value) || 10000,
          position_size_pct: parseFloat(root.querySelector("#bt-size").value) || 0.25,
          stop_loss_pct: slPct > 0 ? slPct : null,
          take_profit_pct: tpPct > 0 ? tpPct : null,
          fee_rate: (parseFloat(root.querySelector("#bt-fee").value) || 0) / 100.0,
          slippage_rate: (parseFloat(root.querySelector("#bt-slip").value) || 0) / 100.0,
        },
      };
      const resp = await apiPost("/api/backtest/run", payload, { signal: controller.signal });
      if (activeController !== controller) return;
      renderResult(resp.data);
      ctx.refreshHistoryCount();
      ctx.toast(`Hoàn tất Backtest '${stratSelect.value}' (${resp.data.duration_ms}ms)`, "success");
    } catch (err) {
      if (!isAbortError(err)) ctx.toast(err.message, "error");
    } finally {
      if (activeController === controller) {
        activeController = null;
        runBtn.disabled = false;
        stopBtn.disabled = true;
        ctx.setBusy(false);
      }
    }
  }

  stratSelect.addEventListener("change", () => {
    ctx.state.selectedStrategy = stratSelect.value;
    renderParamFields(stratSelect.value);
  });
  runBtn.addEventListener("click", executeRun);
  stopBtn.addEventListener("click", () => stopRun(false));
  resetBtn.addEventListener("click", resetView);
  tradeFilter.addEventListener("input", () => {
    if (lastResult) renderTradesTable(lastResult.trades, tradeFilter.value);
  });
  exportCsvBtn.addEventListener("click", () => {
    if (!lastResult) return;
    downloadTextFile(`trades_${lastResult.strategy_name}.csv`, tradesToCsv(lastResult.trades), "text/csv;charset=utf-8");
  });

  renderParamFields(activeStratName);
  renderIcons();
  if (lastResult) {
    renderResult(lastResult);
  }

  ctx.setRunShortcut(executeRun);
  return () => {
    stopRun(true);
    clearCharts();
    ctx.setRunShortcut(null);
  };
}
