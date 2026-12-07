/**
 * View 3: Blind Out-of-Sample Walk-Forward & Benchmark Comparison
 */
import { apiPost, escHtml, fmtNum, fmtPct, isAbortError, renderIcons } from "../api.js";
import { renderEquityDrawdownChart } from "../charts.js";

export function computeOptimalWalkForwardParams(totalBars) {
  const n = Math.max(0, parseInt(totalBars, 10) || 0);
  if (n < 150) {
    return { folds: 2, trainBars: Math.max(60, Math.floor(n * 0.45)), testBars: Math.max(30, Math.floor((n * 0.55) / 2)) };
  }
  let folds = 3;
  let trainRatio = 0.42;
  let step = 10;
  if (n >= 2500) {
    folds = 5;
    trainRatio = 0.40;
    step = 50;
  } else if (n >= 700) {
    folds = 4;
    trainRatio = 0.42;
    step = 10;
  } else if (n < 250) {
    folds = 2;
    trainRatio = 0.45;
    step = 10;
  }
  const roundDown = (v, s) => Math.max(s, Math.floor(v / s) * s);
  let trainBars = roundDown(n * trainRatio, step);
  let testBars = roundDown((n - trainBars) / folds, step);
  if (testBars < 30) testBars = Math.max(30, Math.floor((n - trainBars) / folds));
  if (trainBars + folds * testBars > n) {
    trainBars = Math.max(60, n - folds * testBars);
  }
  return { folds, trainBars, testBars };
}

export function mountWalkForward(root, ctx) {
  const disposers = [];
  let lastResult = ctx.state.lastWalkForward || null;

  root.innerHTML = `
    <div class="lab-grid">
      <section class="panel stack" aria-label="Cấu hình Walk-Forward">
        <div class="panel-header">
          <h2 class="panel-title"><i data-lucide="git-branch"></i> Kiểm Định Walk-Forward OOS</h2>
        </div>

        <div class="field">
          <label for="wf-preset">Bộ chiến lược ứng viên</label>
          <select id="wf-preset" class="input-select">
            <option value="xauusd_m15">xauusd_m15 — 7 chiến lược tinh gọn cho Vàng M15</option>
            <option value="core_7" selected>core_7 — 7 chiến lược đại diện (Nhanh)</option>
            <option value="all_15">all_15 — Toàn bộ 15 chiến lược</option>
          </select>
        </div>

        <div class="grid-2">
          <div class="field">
            <label for="wf-mode">Chế độ cửa sổ</label>
            <select id="wf-mode" class="input-select">
              <option value="ROLLING" selected>ROLLING</option>
              <option value="ANCHORED">ANCHORED</option>
            </select>
          </div>
          <div class="field">
            <label for="wf-folds">Số Folds</label>
            <input id="wf-folds" type="number" class="input-text" value="3" min="2" max="8" step="1" />
          </div>
          <div class="field">
            <label for="wf-train">Train Bars (tuỳ chọn)</label>
            <input id="wf-train" type="number" class="input-text" value="120" min="60" step="20" />
          </div>
          <div class="field">
            <label for="wf-test">Test OOS Bars</label>
            <input id="wf-test" type="number" class="input-text" value="80" min="30" step="10" />
          </div>
          <div class="field">
            <label for="wf-gran">Phân giải Regime</label>
            <select id="wf-gran" class="input-select">
              <option value="TREND_ONLY" selected>TREND_ONLY (3)</option>
              <option value="COMBINED">COMBINED (6)</option>
            </select>
          </div>
          <div class="field">
            <label for="wf-transition">Chuyển trạng thái</label>
            <select id="wf-transition" class="input-select">
              <option value="HOLD_UNTIL_EXIT" selected>HOLD_UNTIL_EXIT</option>
              <option value="CLOSE_ON_SWITCH">CLOSE_ON_SWITCH</option>
            </select>
          </div>
          <div class="field">
            <label for="wf-fee">Phí giao dịch (%)</label>
            <input id="wf-fee" type="number" class="input-text" value="0.015" min="0" max="1" step="0.005" />
          </div>
          <div class="field">
            <label for="wf-slip">Slippage (%)</label>
            <input id="wf-slip" type="number" class="input-text" value="0.01" min="0" max="1" step="0.005" />
          </div>
          <div class="field">
            <label for="wf-sl">Stop Loss (%)</label>
            <input id="wf-sl" type="number" class="input-text" value="0.45" min="0" max="50" step="0.05" />
          </div>
          <div class="field">
            <label for="wf-tp">Take Profit (%)</label>
            <input id="wf-tp" type="number" class="input-text" value="1.1" min="0" max="100" step="0.1" />
          </div>
        </div>

        <div id="wf-budget-box" style="padding:9px 12px; border-radius:8px; border:1px solid var(--color-border); background:rgba(30,41,59,0.45); font-size:12px;"></div>

        <button type="button" id="wf-auto-btn" class="btn btn-secondary btn-sm btn-full">
          <i data-lucide="wand-2"></i>
          <span>Tự Động Tối Ưu Folds / Train / Test Theo Số Nến</span>
        </button>

        <button type="button" id="wf-run-btn" class="btn btn-primary btn-full">
          <i data-lucide="play-circle"></i>
          <span>Chạy Walk-Forward OOS</span>
        </button>

        <div class="grid-2">
          <button type="button" id="wf-stop-btn" class="btn btn-danger btn-full" disabled>
            <i data-lucide="square"></i>
            <span>Dừng Chạy</span>
          </button>
          <button type="button" id="wf-reset-btn" class="btn btn-secondary btn-full">
            <i data-lucide="rotate-ccw"></i>
            <span>Reset</span>
          </button>
        </div>
      </section>

      <section class="stack" aria-label="Kết quả Walk-Forward">
        <div id="wf-kpi-strip" class="kpi-grid"></div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="trending-up"></i> Chuỗi Equity OOS Ghép Nối (Stitched Out-of-Sample)</h2>
            <span id="wf-status-badge"></span>
          </div>
          <div id="wf-eq-chart" class="chart-box chart-box-sm">
            <div class="empty-state">
              <i data-lucide="git-branch"></i>
              <div>Nhấn <strong>Chạy Walk-Forward OOS</strong> để huấn luyện lại theo từng fold và kiểm định mù Out-of-Sample.</div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="trophy"></i> So Sánh REGIME_ADAPTIVE_BOT vs Từng Chiến Lược Đơn Lẻ (Cùng Cửa Sổ OOS)</h2>
          </div>
          <div id="wf-bench-wrap" class="table-wrap">
            <div class="empty-state">Chưa có dữ liệu so sánh Benchmark.</div>
          </div>
        </div>

        <div class="grid-2">
          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title"><i data-lucide="table"></i> Kết Quả Từng Fold OOS</h2>
            </div>
            <div id="wf-folds-wrap" class="table-wrap">
              <div class="empty-state">Chưa có dữ liệu Folds.</div>
            </div>
          </div>

          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title"><i data-lucide="shuffle"></i> Tiến Hóa Chính Sách Qua Các Folds</h2>
            </div>
            <div id="wf-evo-wrap" class="table-wrap">
              <div class="empty-state">Chưa có dữ liệu Policy Evolution.</div>
            </div>
          </div>
        </div>
      </section>
    </div>
  `;

  const runBtn = root.querySelector("#wf-run-btn");

  function clearCharts() {
    while (disposers.length) {
      try {
        disposers.pop()();
      } catch (_) {}
    }
  }

  function renderResult(data) {
    lastResult = data;
    ctx.state.lastWalkForward = data;
    clearCharts();

    const m = data.stitched_oos_metrics || {};
    const ret = Number(m.total_return_pct || 0);
    const dd = Math.abs(Number(m.max_drawdown_pct || 0));
    const sharpe = Number(m.sharpe_annual || 0);
    const trades = Number(m.total_trades || 0);

    root.querySelector("#wf-kpi-strip").innerHTML = `
      <div class="kpi-card">
        <span class="kpi-label">Stitched OOS Return</span>
        <span class="kpi-value ${ret >= 0 ? "pos" : "neg"}">${fmtPct(ret)}</span>
        <span class="kpi-sub mono">${data.mode} · ${(data.folds || []).length} folds</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Stitched OOS Sharpe</span>
        <span class="kpi-value ${sharpe >= 1 ? "pos" : sharpe < 0 ? "neg" : ""}">${fmtNum(sharpe, 2)}</span>
        <span class="kpi-sub">Chuẩn hóa theo năm</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Stitched Max DD</span>
        <span class="kpi-value neg">-${fmtNum(dd, 2)}%</span>
        <span class="kpi-sub mono">${data.duration_ms}ms</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Tổng Lệnh OOS</span>
        <span class="kpi-value info">${trades}</span>
        <span class="kpi-sub">Kiểm định mù không rò rỉ</span>
      </div>
    `;

    root.querySelector("#wf-status-badge").innerHTML =
      data.status === "PASS"
        ? `<span class="badge badge-pass">STATUS: PASS</span>`
        : `<span class="badge badge-warn">STATUS: ${escHtml(data.status)}</span>`;

    if (data.stitched_oos_equity && data.stitched_oos_equity.length) {
      const eqRes = renderEquityDrawdownChart(root.querySelector("#wf-eq-chart"), {
        equitySeries: data.stitched_oos_equity,
        drawdownSeries: data.stitched_oos_drawdown,
      });
      disposers.push(eqRes.dispose);
    }

    const benches = data.benchmarks || [];
    root.querySelector("#wf-bench-wrap").innerHTML = benches.length
      ? `
      <table class="data-table">
        <thead>
          <tr>
            <th>Hạng</th>
            <th>Chiến Lược</th>
            <th>Nhóm</th>
            <th>OOS Return %</th>
            <th>OOS Max DD %</th>
            <th>OOS Sharpe</th>
            <th>Số Lệnh</th>
          </tr>
        </thead>
        <tbody>
          ${benches
            .map((b, idx) => {
              const isBot = b.strategy_id === "REGIME_ADAPTIVE_BOT";
              return `
              <tr class="${isBot ? "highlight-row" : ""}">
                <td class="num">#${idx + 1}</td>
                <td class="mono">
                  ${isBot ? `<span class="badge badge-pass">${escHtml(b.strategy_id)}</span>` : escHtml(b.strategy_id)}
                </td>
                <td><span class="badge badge-muted">${escHtml(b.family)}</span></td>
                <td class="num ${b.oos_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(b.oos_return_pct)}</td>
                <td class="num neg">-${fmtNum(Math.abs(b.oos_max_drawdown_pct || 0), 2)}%</td>
                <td class="num">${fmtNum(b.oos_sharpe_annual, 2)}</td>
                <td class="num">${b.oos_trades ?? 0}</td>
              </tr>
            `;
            })
            .join("")}
        </tbody>
      </table>
    `
      : `<div class="empty-state">Không có dữ liệu Benchmark.</div>`;

    const folds = data.folds || [];
    root.querySelector("#wf-folds-wrap").innerHTML = folds.length
      ? `
      <table class="data-table">
        <thead>
          <tr>
            <th>Fold</th>
            <th>Train/Test</th>
            <th>OOS Return</th>
            <th>Max DD</th>
            <th>Trades</th>
          </tr>
        </thead>
        <tbody>
          ${folds
            .map(
              (f) => `
            <tr>
              <td class="num">F${f.fold_id}</td>
              <td class="num">${f.train_bars} / ${f.test_bars}</td>
              <td class="num ${f.oos_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(f.oos_return_pct)}</td>
              <td class="num neg">-${fmtNum(Math.abs(f.oos_max_drawdown_pct || 0), 2)}%</td>
              <td class="num">${f.oos_trades ?? 0}</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `
      : `<div class="empty-state">Không có fold hoàn tất.</div>`;

    const evo = data.policy_evolution || [];
    root.querySelector("#wf-evo-wrap").innerHTML = evo.length
      ? `
      <table class="data-table">
        <thead>
          <tr>
            <th>Fold</th>
            <th>Regime</th>
            <th>Chiến Lược Chọn</th>
            <th>Score</th>
          </tr>
        </thead>
        <tbody>
          ${evo
            .map(
              (e) => `
            <tr>
              <td class="num">F${e.fold_id}</td>
              <td class="mono">${escHtml(e.regime)}</td>
              <td><span class="badge ${e.selected_candidate_id === "CASH" ? "badge-warn" : "badge-info"}">${escHtml(e.selected_candidate_id)}</span></td>
              <td class="num">${fmtNum(e.score, 2)}</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `
      : `<div class="empty-state">Không có dữ liệu Policy Evolution.</div>`;

    renderIcons();
  }

  const stopBtn = root.querySelector("#wf-stop-btn");
  const resetBtn = root.querySelector("#wf-reset-btn");
  const autoBtn = root.querySelector("#wf-auto-btn");
  const budgetBox = root.querySelector("#wf-budget-box");
  const foldsEl = root.querySelector("#wf-folds");
  const trainEl = root.querySelector("#wf-train");
  const testEl = root.querySelector("#wf-test");
  const globalDatasetEl = document.getElementById("global-dataset-select");
  let activeController = null;

  function getActiveDatasetBars() {
    const cur = (ctx.state.datasets || []).find((d) => d.dataset_id === ctx.state.datasetId);
    return cur && cur.bars > 0 ? Number(cur.bars) : 0;
  }

  function updateBudgetMeter() {
    const total = getActiveDatasetBars();
    const folds = parseInt(foldsEl.value, 10) || 1;
    const train = parseInt(trainEl.value, 10) || 0;
    const test = parseInt(testEl.value, 10) || 0;
    const needed = train + folds * test;
    const oosTotal = folds * test;

    if (total <= 0) {
      budgetBox.innerHTML = `<span class="mono">Cần: <strong>${needed.toLocaleString()}</strong> nến (OOS ghép: ${oosTotal.toLocaleString()} nến)</span>`;
      return;
    }
    const ok = needed <= total;
    const pct = Math.min(100, (needed / total) * 100);
    budgetBox.style.borderColor = ok ? "rgba(34,197,94,0.45)" : "rgba(239,68,68,0.55)";
    budgetBox.style.background = ok ? "rgba(34,197,94,0.08)" : "rgba(239,68,68,0.10)";
    budgetBox.innerHTML = `
      <div class="mono" style="display:flex; justify-content:space-between; gap:8px;">
        <span>Bảng hiện tại: <strong>${total.toLocaleString()}</strong> nến</span>
        <span style="color:${ok ? "#4ADE80" : "#F87171"}; font-weight:700;">
          ${ok ? `Hợp lệ (${pct.toFixed(1)}%)` : `Vượt quá ${(needed - total).toLocaleString()} nến!`}
        </span>
      </div>
      <div class="mono" style="margin-top:3px; color:var(--text-muted); font-size:11.5px;">
        Tổng dùng: ${needed.toLocaleString()} · OOS ghép nối: ${oosTotal.toLocaleString()} nến (${folds} folds × ${test})
      </div>
    `;
  }

  function applyOptimalForDataset(showToast = false) {
    const total = getActiveDatasetBars();
    if (total <= 0) {
      updateBudgetMeter();
      return;
    }
    const opt = computeOptimalWalkForwardParams(total);
    foldsEl.value = String(opt.folds);
    trainEl.value = String(opt.trainBars);
    testEl.value = String(opt.testBars);
    updateBudgetMeter();
    if (showToast) {
      ctx.toast(
        `Đã tối ưu cho ${total.toLocaleString()} nến: ${opt.folds} folds · Train ${opt.trainBars} · Test ${opt.testBars}`,
        "success"
      );
    }
  }

  function stopRun(silent = false) {
    if (activeController) {
      activeController.abort();
      activeController = null;
      runBtn.disabled = false;
      stopBtn.disabled = true;
      ctx.setBusy(false);
      if (!silent) ctx.toast("Đã dừng kiểm định Walk-Forward.", "info");
    }
  }

  function resetView() {
    stopRun(true);
    lastResult = null;
    ctx.state.lastWalkForward = null;
    clearCharts();
    root.querySelector("#wf-preset").value = "core_7";
    root.querySelector("#wf-mode").value = "ROLLING";
    root.querySelector("#wf-gran").value = "TREND_ONLY";
    root.querySelector("#wf-transition").value = "HOLD_UNTIL_EXIT";
    applyOptimalForDataset(false);
    root.querySelector("#wf-kpi-strip").innerHTML = "";
    root.querySelector("#wf-status-badge").innerHTML = "";
    root.querySelector("#wf-eq-chart").innerHTML = `<div class="empty-state"><i data-lucide="git-branch"></i><div>Nhấn <strong>Chạy Walk-Forward OOS</strong> để huấn luyện lại theo từng fold và kiểm định mù Out-of-Sample.</div></div>`;
    root.querySelector("#wf-bench-wrap").innerHTML = `<div class="empty-state">Chưa có dữ liệu so sánh Benchmark.</div>`;
    root.querySelector("#wf-folds-wrap").innerHTML = `<div class="empty-state">Chưa có dữ liệu Folds.</div>`;
    const evoWrap = root.querySelector("#wf-evo-wrap");
    if (evoWrap) evoWrap.innerHTML = `<div class="empty-state">Chưa có dữ liệu Policy Evolution.</div>`;
    renderIcons();
    ctx.toast("Đã reset & tự tối ưu cấu hình Walk-Forward theo bộ dữ liệu hiện tại.", "info");
  }

  async function executeRun() {
    stopRun(true);
    const controller = new AbortController();
    activeController = controller;
    runBtn.disabled = true;
    stopBtn.disabled = false;
    ctx.setBusy(true, "Đang chạy Walk-Forward OOS...");
    try {
      const slPct = (parseFloat(root.querySelector("#wf-sl").value) || 0) / 100.0;
      const tpPct = (parseFloat(root.querySelector("#wf-tp").value) || 0) / 100.0;
      const feeRate = (parseFloat(root.querySelector("#wf-fee").value) || 0) / 100.0;
      const slipRate = (parseFloat(root.querySelector("#wf-slip").value) || 0) / 100.0;
      const payload = {
        dataset_id: ctx.state.datasetId,
        preset: root.querySelector("#wf-preset").value,
        mode: root.querySelector("#wf-mode").value,
        folds: parseInt(root.querySelector("#wf-folds").value, 10) || 3,
        train_bars: parseInt(root.querySelector("#wf-train").value, 10) || null,
        test_bars: parseInt(root.querySelector("#wf-test").value, 10) || null,
        transition_policy: root.querySelector("#wf-transition").value,
        engine_config: {
          fee_rate: feeRate,
          slippage_rate: slipRate,
          stop_loss_pct: slPct > 0 ? slPct : null,
          take_profit_pct: tpPct > 0 ? tpPct : null,
        },
        detector_config: {
          granularity: root.querySelector("#wf-gran").value,
        },
      };
      const resp = await apiPost("/api/walk-forward/run", payload, { signal: controller.signal });
      if (activeController !== controller) return;
      renderResult(resp.data);
      ctx.refreshHistoryCount();
      ctx.toast(`Hoàn tất Walk-Forward (${(resp.data.folds || []).length} folds, ${resp.data.duration_ms}ms)`, "success");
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

  const onDatasetChanged = () => applyOptimalForDataset(false);
  if (globalDatasetEl) {
    globalDatasetEl.addEventListener("change", onDatasetChanged);
  }
  [foldsEl, trainEl, testEl].forEach((el) => el.addEventListener("input", updateBudgetMeter));
  autoBtn.addEventListener("click", () => applyOptimalForDataset(true));
  runBtn.addEventListener("click", executeRun);
  stopBtn.addEventListener("click", () => stopRun(false));
  resetBtn.addEventListener("click", resetView);
  applyOptimalForDataset(false);
  renderIcons();
  if (lastResult) renderResult(lastResult);

  ctx.setRunShortcut(executeRun);
  return () => {
    if (globalDatasetEl) {
      globalDatasetEl.removeEventListener("change", onDatasetChanged);
    }
    stopRun(true);
    clearCharts();
    ctx.setRunShortcut(null);
  };
}
