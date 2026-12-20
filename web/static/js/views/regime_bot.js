/**
 * View 2: Regime Intelligence & Auto-Bot (Causal Detector + Trainer + Adaptive Meta-Strategy)
 */
import { apiPost, downloadTextFile, escHtml, fmtNum, fmtPct, isAbortError, renderIcons } from "../api.js";
import { bindZoomControls, renderEquityDrawdownChart, renderOhlcChart } from "../charts.js";

function regimeBadgeClass(reg) {
  const r = String(reg || "");
  if (r.startsWith("BULL")) return "badge-pass";
  if (r.startsWith("BEAR")) return "badge-fail";
  return "badge-warn";
}

function heatBg(score, minVal, maxVal) {
  if (!Number.isFinite(score)) return "rgba(30, 41, 59, 0.45)";
  if (score >= 0) {
    const ratio = maxVal > 0 ? Math.min(1, score / maxVal) : 0.3;
    return `rgba(34, 197, 94, ${(0.12 + 0.42 * ratio).toFixed(2)})`;
  }
  const ratio = minVal < 0 ? Math.min(1, Math.abs(score / minVal)) : 0.3;
  return `rgba(239, 68, 68, ${(0.12 + 0.40 * ratio).toFixed(2)})`;
}

export function mountRegimeBot(root, ctx) {
  const disposers = [];
  let lastResult = ctx.state.lastRegime || null;

  root.innerHTML = `
    <div class="lab-grid">
      <section class="panel stack" aria-label="Cấu hình Regime Auto-Bot">
        <div class="panel-header">
          <h2 class="panel-title"><i data-lucide="cpu"></i> Huấn Luyện &amp; Điều Phối Bot</h2>
        </div>

        <div class="field">
          <label for="rg-preset">Bộ chiến lược ứng viên</label>
          <select id="rg-preset" class="input-select">
            <option value="xauusd_m15">xauusd_m15 — 7 chiến lược tinh gọn cho Vàng M15 (Bỏ Gap/Scalp nhiễu)</option>
            <option value="core_7" selected>core_7 — 7 chiến lược đại diện 7 phong cách (Nhanh)</option>
            <option value="all_15">all_15 — Toàn bộ 15 chiến lược built-in</option>
          </select>
        </div>

        <div class="grid-2">
          <div class="field">
            <label for="rg-granularity">Độ phân giải chế độ</label>
            <select id="rg-granularity" class="input-select">
              <option value="COMBINED" selected>COMBINED (6 chế độ)</option>
              <option value="TREND_ONLY">TREND_ONLY (3 chế độ)</option>
            </select>
          </div>
          <div class="field">
            <label for="rg-transition">Chính sách chuyển lệnh</label>
            <select id="rg-transition" class="input-select">
              <option value="HOLD_UNTIL_EXIT" selected>HOLD_UNTIL_EXIT</option>
              <option value="CLOSE_ON_SWITCH">CLOSE_ON_SWITCH</option>
            </select>
          </div>
          <div class="field">
            <label for="rg-split">Tỷ lệ Train IS (%)</label>
            <input id="rg-split" type="number" class="input-text" value="60" min="40" max="80" step="5" />
          </div>
          <div class="field">
            <label for="rg-confirm">Hysteresis (số nến)</label>
            <input id="rg-confirm" type="number" class="input-text" value="3" min="1" max="10" step="1" />
          </div>
          <div class="field">
            <label for="rg-objective">Mục tiêu chấm điểm</label>
            <select id="rg-objective" class="input-select">
              <option value="COMPOSITE" selected>COMPOSITE</option>
              <option value="RETURN">RETURN</option>
              <option value="PROFIT_FACTOR">PROFIT_FACTOR</option>
              <option value="SHARPE_PROXY">SHARPE_PROXY</option>
            </select>
          </div>
          <div class="field">
            <label for="rg-min-score">Ngưỡng điểm tối thiểu</label>
            <input id="rg-min-score" type="number" class="input-text" value="0.0" step="0.5" />
          </div>
        </div>

        <label class="checkbox-row">
          <input id="rg-cash-gate" type="checkbox" checked />
          <span>Bật cổng bảo vệ CASH (đứng ngoài nếu điểm &lt; ngưỡng)</span>
        </label>

        <div class="panel-header" style="margin-top:4px; margin-bottom:2px;">
          <h3 class="panel-title"><i data-lucide="brain"></i> Meta-Labeling ML &amp; Triple-Barrier</h3>
        </div>
        <label class="checkbox-row">
          <input id="rb-meta-ml" type="checkbox" />
          <span>Bật Bộ lọc Meta-Labeling ML (khuyên dùng — lọc kèo nhiễu)</span>
        </label>
        <div class="grid-2">
          <div class="field">
            <label for="rb-meta-prob">Ngưỡng ML (%)</label>
            <input id="rb-meta-prob" type="number" class="input-text" value="50" min="35" max="80" step="1" />
          </div>
          <div class="field">
            <label for="rb-max-hold">Time Barrier (nến, 0=tắt)</label>
            <input id="rb-max-hold" type="number" class="input-text" value="0" min="0" max="200" step="4" />
          </div>
        </div>
        <label class="checkbox-row">
          <input id="rb-use-atr" type="checkbox" />
          <span>Dùng SL/TP động theo ATR (tùy chọn)</span>
        </label>

        <div class="panel-header" style="margin-top:4px; margin-bottom:2px;">
          <h3 class="panel-title"><i data-lucide="shield-check"></i> Chi Phí &amp; Quản Trị Rủi Ro</h3>
        </div>
        <div class="grid-2">
          <div class="field">
            <label for="rg-fee">Phí giao dịch (%)</label>
            <input id="rg-fee" type="number" class="input-text" value="0.01" min="0" max="1" step="0.005" />
          </div>
          <div class="field">
            <label for="rg-slip">Slippage (%)</label>
            <input id="rg-slip" type="number" class="input-text" value="0.01" min="0" max="1" step="0.005" />
          </div>
          <div class="field">
            <label for="rg-sl">Stop Loss (%)</label>
            <input id="rg-sl" type="number" class="input-text" value="5" min="0" max="50" step="0.25" />
          </div>
          <div class="field">
            <label for="rg-tp">Take Profit (%)</label>
            <input id="rg-tp" type="number" class="input-text" value="12" min="0" max="100" step="0.5" />
          </div>
        </div>

        <button type="button" id="rg-run-btn" class="btn btn-primary btn-full">
          <i data-lucide="sparkles"></i>
          <span>Huấn Luyện IS &amp; Chạy Bot OOS</span>
        </button>

        <div class="grid-2">
          <button type="button" id="rg-stop-btn" class="btn btn-danger btn-full" disabled>
            <i data-lucide="square"></i>
            <span>Dừng Chạy</span>
          </button>
          <button type="button" id="rg-reset-btn" class="btn btn-secondary btn-full">
            <i data-lucide="rotate-ccw"></i>
            <span>Reset</span>
          </button>
        </div>

        <button type="button" id="rg-save-vault" class="btn btn-primary btn-full" disabled style="background:#0EA5E9; border-color:#0EA5E9;">
          <i data-lucide="bookmark-plus"></i>
          <span>Lưu Vào Kho Policy (Không Cần Tải File)</span>
        </button>

        <div class="grid-2">
          <button type="button" id="rg-weekly-report" class="btn btn-secondary btn-full" disabled>
            <i data-lucide="file-text"></i>
            <span>Báo Cáo Tuần</span>
          </button>
          <button type="button" id="rg-download-policy" class="btn btn-secondary btn-full" disabled>
            <i data-lucide="file-json"></i>
            <span>Tải .JSON</span>
          </button>
        </div>
      </section>

      <section class="stack" aria-label="Kết quả Regime Bot">
        <div id="rg-meta-summary" style="display:none;"></div>
        <div id="rg-kpi-strip" class="kpi-grid"></div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="activity"></i> Giá OHLC + Dải Chế Độ Thị Trường (Regime Ribbon)</h2>
            <div class="chart-toolbar" id="rg-ohlc-toolbar">
              <span class="badge badge-pass">BULL</span>
              <span class="badge badge-warn">SIDEWAYS</span>
              <span class="badge badge-fail">BEAR</span>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="in">+</button>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="out">-</button>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="reset">Reset</button>
            </div>
          </div>
          <div id="rg-ohlc-chart" class="chart-box">
            <div class="empty-state">
              <i data-lucide="cpu"></i>
              <div>Nhấn <strong>Huấn Luyện IS &amp; Chạy Bot OOS</strong> để tự động học chiến lược tối ưu theo từng chế độ thị trường.</div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="grid-3x3"></i> Ma Trận Điểm Regime × Strategy &amp; Policy Map</h2>
            <span class="label-xs">VIỀN XANH + ★ = CHIẾN LƯỢC ĐƯỢC CHỌN</span>
          </div>
          <div id="rg-heatmap-wrap" class="table-wrap">
            <div class="empty-state">Chưa có ma trận huấn luyện.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="trending-up"></i> Đường Cong Vốn OOS Của Regime Adaptive Bot</h2>
          </div>
          <div id="rg-eq-chart" class="chart-box chart-box-sm">
            <div class="empty-state">Chưa có dữ liệu Equity OOS.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="scroll-text"></i> Nhật Ký Điều Phối Chiến Lược (Decision Log — 60 dòng mới nhất)</h2>
          </div>
          <div id="rg-decision-wrap" class="table-wrap">
            <div class="empty-state">Chưa có nhật ký điều phối.</div>
          </div>
        </div>
      </section>
    </div>
  `;

  const runBtn = root.querySelector("#rg-run-btn");
  const stopBtn = root.querySelector("#rg-stop-btn");
  const resetBtn = root.querySelector("#rg-reset-btn");
  const saveVaultBtn = root.querySelector("#rg-save-vault");
  const dlBtn = root.querySelector("#rg-download-policy");
  const weeklyBtn = root.querySelector("#rg-weekly-report");
  let activeController = null;

  function clearCharts() {
    while (disposers.length) {
      try {
        disposers.pop()();
      } catch (_) {}
    }
  }

  function renderResult(data) {
    lastResult = data;
    ctx.state.lastRegime = data;
    clearCharts();

    const m = data.oos_metrics || {};
    const ret = Number(m.total_return_pct || 0);
    const dd = Math.abs(Number(m.max_drawdown_pct || 0));
    const sharpe = Number(m.sharpe_annual || 0);
    const cashCount = (data.policy_summary || []).filter((r) => r.selected_candidate_id === "CASH").length;

    const metaSummaryEl = root.querySelector("#rg-meta-summary");
    if (data.meta_labeling?.enabled) {
      const diag = data.meta_labeling.diagnostics || {};
      const nSamples = Number(diag.n_samples ?? 0);
      const posRatePct = Number(diag.positive_rate ?? 0) * 100.0;
      const blocked = Number(data.meta_labeling.blocked_oos_signals ?? 0);
      const minProbPct = Number(data.meta_labeling.min_prob ?? 0.5) * 100.0;
      const fitted = !!diag.is_fitted;
      metaSummaryEl.style.display = "block";
      metaSummaryEl.innerHTML = `
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; padding:10px 14px; border-radius:10px; border:1px solid rgba(56,189,248,0.45); background:rgba(56,189,248,0.10); font-size:13px;">
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <span class="badge ${fitted ? "badge-pass" : "badge-warn"}">META-LABELING ML ${fitted ? "ĐÃ HUẤN LUYỆN" : "PASS-THROUGH"}</span>
            <span>Mẫu Train: <strong>${nSamples}</strong> · Tỷ lệ thắng (Positive Rate): <strong>${fmtNum(posRatePct, 1)}%</strong> · Ngưỡng: <strong>≥ ${fmtNum(minProbPct, 0)}%</strong></span>
          </div>
          <span class="badge badge-info mono">Đã lọc bỏ ${blocked} tín hiệu OOS nhiễu</span>
        </div>
      `;
    } else {
      metaSummaryEl.style.display = "none";
      metaSummaryEl.innerHTML = "";
    }

    root.querySelector("#rg-kpi-strip").innerHTML = `
      <div class="kpi-card">
        <span class="kpi-label">OOS Total Return</span>
        <span class="kpi-value ${ret >= 0 ? "pos" : "neg"}">${fmtPct(ret)}</span>
        <span class="kpi-sub mono">Train ${data.train_bars} · OOS ${data.oos_bars} nến</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">OOS Sharpe Ratio</span>
        <span class="kpi-value ${sharpe >= 1 ? "pos" : sharpe < 0 ? "neg" : ""}">${fmtNum(sharpe, 2)}</span>
        <span class="kpi-sub mono">${data.transition_policy}</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">OOS Max Drawdown</span>
        <span class="kpi-value neg">-${fmtNum(dd, 2)}%</span>
        <span class="kpi-sub mono">${data.duration_ms}ms train+eval</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Chế Độ Đã Ánh Xạ</span>
        <span class="kpi-value info">${(data.policy_summary || []).length}</span>
        <span class="kpi-sub">${cashCount} chế độ bảo vệ CASH</span>
      </div>
    `;

    const ohlcRes = renderOhlcChart(root.querySelector("#rg-ohlc-chart"), {
      candles: data.candles,
      markers: data.markers,
      regimeSeries: data.regime_series,
    });
    disposers.push(ohlcRes.dispose);
    bindZoomControls(root.querySelector("#rg-ohlc-toolbar"), ohlcRes.chart);

    const eqRes = renderEquityDrawdownChart(root.querySelector("#rg-eq-chart"), {
      equitySeries: data.equity_series,
      drawdownSeries: data.drawdown_series,
    });
    disposers.push(eqRes.dispose);

    // Heatmap
    const rows = data.policy_summary || [];
    const candIds = data.candidate_ids || [];
    const allScores = rows.flatMap((r) => Object.values(r.candidate_scores || {})).filter(Number.isFinite);
    const minScore = allScores.length ? Math.min(...allScores) : -1;
    const maxScore = allScores.length ? Math.max(...allScores) : 1;

    root.querySelector("#rg-heatmap-wrap").innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Chế Độ Thị Trường</th>
            <th>Bot Chọn</th>
            <th>Điểm</th>
            ${candIds.map((c) => `<th>${escHtml(c)}</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              const isCash = r.selected_candidate_id === "CASH";
              return `
              <tr>
                <td><span class="badge ${regimeBadgeClass(r.regime)}">${escHtml(r.regime)}</span></td>
                <td>
                  <span class="badge ${isCash ? "badge-warn" : "badge-info"}">
                    ${isCash ? "CASH (Đứng Ngoài)" : escHtml(r.selected_candidate_id)}
                  </span>
                </td>
                <td class="num ${r.score >= 0 ? "pos" : "neg"}">${fmtNum(r.score, 2)}</td>
                ${candIds
                  .map((cid) => {
                    const sc = r.candidate_scores?.[cid];
                    const isWinner = r.selected_candidate_id === cid;
                    if (sc === undefined) {
                      return `<td class="num" style="color:var(--color-muted-foreground);text-align:center;">—</td>`;
                    }
                    return `
                      <td>
                        <div class="heat-cell ${isWinner ? "heat-winner" : ""}" style="background:${heatBg(sc, minScore, maxScore)};">
                          ${isWinner ? "★ " : ""}${fmtNum(sc, 2)}
                        </div>
                      </td>
                    `;
                  })
                  .join("")}
              </tr>
            `;
            })
            .join("")}
        </tbody>
      </table>
    `;

    // Decision log (last 60 entries)
    const dlog = (data.decision_log || []).slice(-60).reverse();
    root.querySelector("#rg-decision-wrap").innerHTML = dlog.length
      ? `
      <table class="data-table">
        <thead>
          <tr>
            <th>Bar</th>
            <th>Regime Ổn Định</th>
            <th>Chiến Lược Mục Tiêu</th>
            <th>Chủ Sở Hữu Lệnh</th>
            <th>Hành Động</th>
          </tr>
        </thead>
        <tbody>
          ${dlog
            .map(
              (d) => `
            <tr>
              <td class="num">${d.bar_index ?? ""}</td>
              <td><span class="badge ${regimeBadgeClass(d.stable_regime)}">${escHtml(d.stable_regime)}</span></td>
              <td class="mono">${escHtml(d.target_candidate_id || "CASH")}</td>
              <td class="mono">${escHtml(d.owner_candidate_id || "—")}</td>
              <td>${escHtml(d.action || "HOLD")}</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `
      : `<div class="empty-state">Không có bản ghi decision_log.</div>`;

    saveVaultBtn.disabled = !data.policy_map;
    dlBtn.disabled = !data.policy_map;
    weeklyBtn.disabled = !data.policy_map;
    renderIcons();
  }

  function stopRun(silent = false) {
    if (activeController) {
      activeController.abort();
      activeController = null;
      runBtn.disabled = false;
      stopBtn.disabled = true;
      ctx.setBusy(false);
      if (!silent) ctx.toast("Đã dừng huấn luyện Regime Auto-Bot.", "info");
    }
  }

  function resetView() {
    stopRun(true);
    lastResult = null;
    ctx.state.lastRegime = null;
    clearCharts();
    root.querySelector("#rg-preset").value = "core_7";
    root.querySelector("#rg-granularity").value = "COMBINED";
    root.querySelector("#rg-transition").value = "HOLD_UNTIL_EXIT";
    root.querySelector("#rg-split").value = "60";
    root.querySelector("#rg-confirm").value = "3";
    root.querySelector("#rg-objective").value = "COMPOSITE";
    root.querySelector("#rg-min-score").value = "0.0";
    root.querySelector("#rg-cash-gate").checked = true;
    root.querySelector("#rb-meta-ml").checked = false;
    root.querySelector("#rb-meta-prob").value = "50";
    root.querySelector("#rb-use-atr").checked = false;
    root.querySelector("#rb-max-hold").value = "0";
    root.querySelector("#rg-fee").value = "0.01";
    root.querySelector("#rg-slip").value = "0.01";
    root.querySelector("#rg-sl").value = "5";
    root.querySelector("#rg-tp").value = "12";
    const metaSummaryEl = root.querySelector("#rg-meta-summary");
    metaSummaryEl.style.display = "none";
    metaSummaryEl.innerHTML = "";
    root.querySelector("#rg-kpi-strip").innerHTML = "";
    root.querySelector("#rg-ohlc-chart").innerHTML = `<div class="empty-state"><i data-lucide="cpu"></i><div>Nhấn <strong>Huấn Luyện IS &amp; Chạy Bot OOS</strong> để tự động học chiến lược tối ưu theo từng chế độ thị trường.</div></div>`;
    root.querySelector("#rg-heatmap-wrap").innerHTML = `<div class="empty-state">Chưa có ma trận huấn luyện.</div>`;
    root.querySelector("#rg-eq-chart").innerHTML = `<div class="empty-state">Chưa có dữ liệu Equity OOS.</div>`;
    root.querySelector("#rg-decision-wrap").innerHTML = `<div class="empty-state">Chưa có nhật ký điều phối.</div>`;
    saveVaultBtn.disabled = true;
    dlBtn.disabled = true;
    weeklyBtn.disabled = true;
    renderIcons();
    ctx.toast("Đã reset cấu hình & kết quả Regime Auto-Bot về mặc định.", "info");
  }

  async function executeRun() {
    stopRun(true);
    const controller = new AbortController();
    activeController = controller;
    runBtn.disabled = true;
    stopBtn.disabled = false;
    ctx.setBusy(true, "Đang huấn luyện Regime Trainer...");
    try {
      const slPct = (parseFloat(root.querySelector("#rg-sl").value) || 0) / 100.0;
      const tpPct = (parseFloat(root.querySelector("#rg-tp").value) || 0) / 100.0;
      const feeRate = (parseFloat(root.querySelector("#rg-fee").value) || 0) / 100.0;
      const slipRate = (parseFloat(root.querySelector("#rg-slip").value) || 0) / 100.0;
      const enableMeta = root.querySelector("#rb-meta-ml").checked;
      const metaMinProb = (parseFloat(root.querySelector("#rb-meta-prob").value) || 50) / 100.0;
      const useAtr = root.querySelector("#rb-use-atr").checked;
      const maxHoldBars = parseInt(root.querySelector("#rb-max-hold").value, 10) || 0;
      const payload = {
        dataset_id: ctx.state.datasetId,
        preset: root.querySelector("#rg-preset").value,
        train_ratio: (parseFloat(root.querySelector("#rg-split").value) || 60) / 100.0,
        transition_policy: root.querySelector("#rg-transition").value,
        enable_meta_labeling: enableMeta,
        meta_min_prob: metaMinProb,
        engine_config: {
          fee_rate: feeRate,
          slippage_rate: slipRate,
          stop_loss_pct: slPct > 0 ? slPct : null,
          take_profit_pct: tpPct > 0 ? tpPct : null,
          use_atr_sl_tp: useAtr,
          max_holding_bars: maxHoldBars > 0 ? maxHoldBars : null,
        },
        detector_config: {
          granularity: root.querySelector("#rg-granularity").value,
          min_confirm_bars: parseInt(root.querySelector("#rg-confirm").value, 10) || 3,
        },
        trainer_config: {
          objective: root.querySelector("#rg-objective").value,
          min_score_to_trade: parseFloat(root.querySelector("#rg-min-score").value) || 0.0,
          allow_cash_regime: root.querySelector("#rg-cash-gate").checked,
        },
      };
      const resp = await apiPost("/api/regime/train-and-run", payload, { signal: controller.signal });
      if (activeController !== controller) return;
      renderResult(resp.data);
      ctx.refreshHistoryCount();
      ctx.toast(`Hoàn tất huấn luyện & chạy Regime Auto-Bot (${resp.data.duration_ms}ms)`, "success");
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

  runBtn.addEventListener("click", executeRun);
  stopBtn.addEventListener("click", () => stopRun(false));
  resetBtn.addEventListener("click", resetView);
  saveVaultBtn.addEventListener("click", async () => {
    if (!lastResult?.policy_map) return;
    const dsLabel = String(lastResult.dataset_id || ctx.state.datasetId || "").replace(/^sqlite:/i, "");
    const presetVal = lastResult.preset || root.querySelector("#rg-preset").value;
    const granVal = root.querySelector("#rg-granularity").value;
    const defaultName = `${dsLabel} · ${presetVal} · ${granVal}`;
    const customName = window.prompt("Đặt tên gợi nhớ cho bản Regime Policy này:", defaultName);
    if (customName === null) return; // user cancelled prompt

    saveVaultBtn.disabled = true;
    try {
      const slPct = (parseFloat(root.querySelector("#rg-sl").value) || 0) / 100.0;
      const tpPct = (parseFloat(root.querySelector("#rg-tp").value) || 0) / 100.0;
      const feeRate = (parseFloat(root.querySelector("#rg-fee").value) || 0) / 100.0;
      const slipRate = (parseFloat(root.querySelector("#rg-slip").value) || 0) / 100.0;
      const useAtr = root.querySelector("#rb-use-atr").checked;
      const maxHoldBars = parseInt(root.querySelector("#rb-max-hold").value, 10) || 0;
      const resp = await apiPost("/api/policies", {
        name: customName.trim() || defaultName,
        dataset_id: lastResult.dataset_id || ctx.state.datasetId,
        preset: presetVal,
        transition_policy: lastResult.transition_policy || root.querySelector("#rg-transition").value,
        oos_metrics: lastResult.oos_metrics || {},
        engine_config: {
          fee_rate: feeRate,
          slippage_rate: slipRate,
          stop_loss_pct: slPct > 0 ? slPct : null,
          take_profit_pct: tpPct > 0 ? tpPct : null,
          use_atr_sl_tp: useAtr,
          max_holding_bars: maxHoldBars > 0 ? maxHoldBars : null,
        },
        policy_map: lastResult.policy_map,
      });
      const saved = resp.policy;
      ctx.state.selectedPolicyId = saved.policy_id;
      ctx.toast(`Đã lưu '${saved.name}' vào Kho Policy! Sang Live Signal chọn trực tiếp là chạy ngay.`, "success");
    } catch (err) {
      ctx.toast(err.message, "error");
    } finally {
      saveVaultBtn.disabled = !lastResult?.policy_map;
    }
  });
  dlBtn.addEventListener("click", () => {
    if (!lastResult?.policy_map) return;
    downloadTextFile(
      `regime_policy_${lastResult.dataset_id}.json`,
      JSON.stringify(lastResult.policy_map, null, 2)
    );
  });
  weeklyBtn.addEventListener("click", async () => {
    if (!lastResult?.policy_map) return;
    weeklyBtn.disabled = true;
    ctx.setBusy(true, "Đang tổng hợp Báo Cáo Tuần (5 trụ cột)...");
    try {
      const slPct = (parseFloat(root.querySelector("#rg-sl").value) || 0) / 100.0;
      const tpPct = (parseFloat(root.querySelector("#rg-tp").value) || 0) / 100.0;
      const feeRate = (parseFloat(root.querySelector("#rg-fee").value) || 0) / 100.0;
      const slipRate = (parseFloat(root.querySelector("#rg-slip").value) || 0) / 100.0;
      const resp = await apiPost("/api/reports/weekly/generate", {
        dataset_id: lastResult.dataset_id || ctx.state.datasetId,
        policy_map: lastResult.policy_map,
        days: 7,
        transition_policy: root.querySelector("#rg-transition").value,
        counterfactual_preset: root.querySelector("#rg-preset").value,
        engine_config: {
          fee_rate: feeRate,
          slippage_rate: slipRate,
          stop_loss_pct: slPct > 0 ? slPct : null,
          take_profit_pct: tpPct > 0 ? tpPct : null,
        },
      });
      const rep = resp.data;
      downloadTextFile(`${rep.report_id}.md`, rep.markdown || "", "text/markdown;charset=utf-8");
      const flagCnt = (rep.diagnostic_flags || []).length;
      ctx.toast(
        `Đã lưu Báo Cáo Tuần '${rep.report_id}' (.json + .md) vào reports/weekly/ (${flagCnt} cờ chẩn đoán).`,
        "success"
      );
    } catch (err) {
      ctx.toast(err.message, "error");
    } finally {
      weeklyBtn.disabled = !lastResult?.policy_map;
      ctx.setBusy(false);
    }
  });

  renderIcons();
  if (lastResult) renderResult(lastResult);

  ctx.setRunShortcut(executeRun);
  return () => {
    stopRun(true);
    clearCharts();
    ctx.setRunShortcut(null);
  };
}
