/**
 * View: Live Signal Monitor (Manual Trading Signal Scanner)
 * Persists configuration & keeps background Auto-Scan / sound alerts running across tab switches.
 */
import { apiPost, escHtml, fmtNum, isAbortError, renderIcons } from "../api.js";
import { bindZoomControls, renderOhlcChart } from "../charts.js";

function actionVisual(action) {
  switch (String(action || "WAIT").toUpperCase()) {
    case "BUY":
      return { border: "#22C55E", bg: "rgba(34, 197, 94, 0.14)", badge: "badge-pass", text: "#22C55E" };
    case "SELL":
      return { border: "#EF4444", bg: "rgba(239, 68, 68, 0.14)", badge: "badge-fail", text: "#EF4444" };
    case "HOLD_LONG":
      return { border: "#16A34A", bg: "rgba(22, 163, 74, 0.10)", badge: "badge-pass", text: "#4ADE80" };
    case "HOLD_SHORT":
      return { border: "#DC2626", bg: "rgba(220, 38, 38, 0.10)", badge: "badge-fail", text: "#F87171" };
    case "EXIT":
      return { border: "#38BDF8", bg: "rgba(56, 189, 248, 0.14)", badge: "badge-info", text: "#38BDF8" };
    case "CASH":
      return { border: "#F59E0B", bg: "rgba(245, 158, 11, 0.12)", badge: "badge-warn", text: "#F59E0B" };
    default:
      return { border: "#64748B", bg: "rgba(100, 116, 139, 0.10)", badge: "badge-warn", text: "#CBD5E1" };
  }
}

function regimeBadgeClass(reg) {
  const r = String(reg || "");
  if (r.startsWith("BULL")) return "badge-pass";
  if (r.startsWith("BEAR")) return "badge-fail";
  return "badge-warn";
}

let sharedAudioCtx = null;

function getAudioContext() {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  if (!sharedAudioCtx) {
    sharedAudioCtx = new Ctx();
  }
  if (sharedAudioCtx.state === "suspended") {
    sharedAudioCtx.resume().catch(() => {});
  }
  return sharedAudioCtx;
}

function playSignalChime(kind = "BUY") {
  const ctx = getAudioContext();
  if (!ctx) return false;
  const now = ctx.currentTime;
  const upper = String(kind || "BUY").toUpperCase();
  const notes =
    upper === "SELL"
      ? [783.99, 659.25, 523.25]
      : upper === "EXIT"
        ? [880.0, 880.0]
        : [523.25, 659.25, 783.99];

  notes.forEach((freq, i) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = upper === "SELL" ? "triangle" : "sine";
    const start = now + i * 0.14;
    const end = start + 0.22;
    osc.frequency.setValueAtTime(freq, start);
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(0.22, start + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, end);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(start);
    osc.stop(end + 0.02);
  });
  return true;
}

function fmtCountdown(msLeft) {
  const totalSec = Math.max(0, Math.ceil(msLeft / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function updateSidebarLivePill(isRunning) {
  const pill = document.querySelector('.nav-item[data-route="live-signal"] .nav-pill');
  if (!pill) return;
  if (isRunning) {
    pill.textContent = "ON";
    pill.style.background = "rgba(34, 197, 94, 0.22)";
    pill.style.color = "#4ADE80";
    pill.style.borderColor = "rgba(34, 197, 94, 0.55)";
  } else {
    pill.textContent = "LIVE";
    pill.style.background = "";
    pill.style.color = "";
    pill.style.borderColor = "";
  }
}

// Persistent session-level store so Live Signal survives tab switches
const liveStore = {
  initialized: false,
  config: {
    mode: null, // resolved on first mount
    transition: "HOLD_UNTIL_EXIT",
    strategy: null,
    sl: "0.5",
    tp: "1.25",
    refreshMt5: true,
    soundAlert: true,
    interval: 0,
  },
  runtime: {
    autoTimer: null,
    activeController: null,
    nextScanAt: 0,
    lastScanClock: "",
    scanCount: 0,
    lastAlertKey: "",
  },
  ctx: null,
  activeView: null, // { renderResult, renderAutoStatus, syncButtons }
};

function getActivePolicyMap(ctx) {
  if (ctx?.state?.uploadedPolicyMap) return ctx.state.uploadedPolicyMap;
  if (ctx?.state?.lastRegime && ctx.state.lastRegime.policy_map) return ctx.state.lastRegime.policy_map;
  return null;
}

function notifyViewSync() {
  const running = !!(liveStore.runtime.autoTimer || liveStore.runtime.activeController);
  updateSidebarLivePill(running);
  if (liveStore.activeView) {
    liveStore.activeView.syncButtons();
    liveStore.activeView.renderAutoStatus();
  }
}

function stopBackgroundScan(silent = false) {
  const rt = liveStore.runtime;
  const hadRequest = !!rt.activeController;
  const hadTimer = !!rt.autoTimer;
  if (rt.activeController) {
    rt.activeController.abort();
    rt.activeController = null;
  }
  if (rt.autoTimer) {
    clearInterval(rt.autoTimer);
    rt.autoTimer = null;
  }
  liveStore.config.interval = 0;
  rt.nextScanAt = 0;
  if (liveStore.ctx && liveStore.activeView) {
    liveStore.ctx.setBusy(false);
  }
  notifyViewSync();
  if (!silent && liveStore.ctx && (hadRequest || hadTimer)) {
    liveStore.ctx.toast(
      hadTimer ? "Đã dừng quét & tắt tự động quét định kỳ." : "Đã dừng quét tín hiệu Live.",
      "info"
    );
  }
}

async function runLiveScan() {
  const ctx = liveStore.ctx;
  if (!ctx) return;
  const cfg = liveStore.config;
  const rt = liveStore.runtime;
  const pm = getActivePolicyMap(ctx);

  if (cfg.mode === "POLICY_MAP" && !pm) {
    ctx.toast(
      "Chưa có RegimePolicyMap. Hãy nạp file .json, chạy Tab Regime Auto-Bot trước, hoặc chọn 'Chiến lược đơn lẻ'.",
      "error"
    );
    return;
  }

  if (rt.activeController) {
    rt.activeController.abort();
  }
  const controller = new AbortController();
  rt.activeController = controller;
  if (liveStore.activeView) {
    ctx.setBusy(true, "Đang quét tín hiệu mới nhất...");
  }
  notifyViewSync();

  try {
    const slPct = (parseFloat(cfg.sl) || 0.5) / 100.0;
    const tpPct = (parseFloat(cfg.tp) || 1.25) / 100.0;
    const payload = {
      dataset_id: ctx.state.datasetId,
      mode: cfg.mode,
      refresh_mt5: !!cfg.refreshMt5,
      transition_policy: cfg.transition || "HOLD_UNTIL_EXIT",
      engine_config: {
        stop_loss_pct: slPct,
        take_profit_pct: tpPct,
        fee_rate: 0.0001,
        slippage_rate: 0.0001,
      },
    };
    if (cfg.mode === "POLICY_MAP") {
      payload.policy_map = pm;
    } else {
      payload.strategy_name = cfg.strategy || ctx.state.selectedStrategy || "ema_trend";
    }

    const resp = await apiPost("/api/signal/scan", payload, { signal: controller.signal });
    if (rt.activeController !== controller) return;

    rt.scanCount += 1;
    rt.lastScanClock = new Date().toLocaleTimeString("vi-VN", { hour12: false });
    ctx.state.lastLiveSignal = resp.data;

    if (liveStore.activeView) {
      liveStore.activeView.renderResult(resp.data);
    }

    const sigObj = resp.data?.signal || {};
    const act = String(sigObj.action || "WAIT").toUpperCase();
    const isActionable = act === "BUY" || act === "SELL" || act === "EXIT";

    if (cfg.soundAlert && isActionable) {
      const alertKey = `${sigObj.bar_time || ""}|${act}`;
      if (alertKey !== rt.lastAlertKey) {
        rt.lastAlertKey = alertKey;
        playSignalChime(act);
      }
    }

    if (liveStore.activeView || isActionable) {
      const prefix = liveStore.activeView ? "Quét xong: " : "[Live Signal] ";
      ctx.toast(`${prefix}${sigObj.action_label || act}`, act === "BUY" || act === "SELL" ? "success" : "info");
    }
  } catch (err) {
    if (!isAbortError(err) && liveStore.activeView) {
      ctx.toast(err.message, "error");
    }
  } finally {
    if (rt.activeController === controller) {
      rt.activeController = null;
      if (liveStore.activeView) {
        ctx.setBusy(false);
      }
      if (rt.autoTimer && cfg.interval > 0) {
        rt.nextScanAt = Date.now() + cfg.interval * 1000;
      }
      notifyViewSync();
    }
  }
}

function setAutoScanInterval(sec, triggerInitial = true) {
  const rt = liveStore.runtime;
  if (rt.autoTimer) {
    clearInterval(rt.autoTimer);
    rt.autoTimer = null;
  }
  const cleanSec = Math.max(0, parseInt(sec, 10) || 0);
  liveStore.config.interval = cleanSec;

  if (cleanSec > 0) {
    rt.nextScanAt = Date.now() + cleanSec * 1000;
    rt.autoTimer = setInterval(() => {
      if (!rt.activeController) {
        rt.nextScanAt = Date.now() + cleanSec * 1000;
        runLiveScan();
      }
    }, cleanSec * 1000);
    if (liveStore.ctx) {
      liveStore.ctx.toast(
        `Đã bật tự động quét nền mỗi ${cleanSec >= 60 ? `${cleanSec / 60} phút` : `${cleanSec} giây`} (vẫn chạy khi chuyển tab).`,
        "info"
      );
    }
    notifyViewSync();
    if (triggerInitial && liveStore.ctx && !liveStore.ctx.state.lastLiveSignal && !rt.activeController) {
      runLiveScan();
    }
  } else {
    rt.nextScanAt = 0;
    notifyViewSync();
  }
}

export function mountLiveSignal(root, ctx) {
  liveStore.ctx = ctx;
  const disposers = [];
  let uiCountdownTimer = null;

  const hasTrainedPolicy = !!(ctx.state.lastRegime && ctx.state.lastRegime.policy_map);
  if (!liveStore.initialized) {
    liveStore.config.mode = ctx.state.uploadedPolicyMap || hasTrainedPolicy ? "POLICY_MAP" : "SINGLE_STRATEGY";
    liveStore.config.strategy = ctx.state.selectedStrategy || ctx.state.strategies[0]?.name || "ema_trend";
    liveStore.initialized = true;
  }

  const cfg = liveStore.config;
  const grouped = {};
  for (const s of ctx.state.strategies) {
    (grouped[s.family] = grouped[s.family] || []).push(s);
  }
  const activeStratName = cfg.strategy || ctx.state.selectedStrategy || ctx.state.strategies[0]?.name || "ema_trend";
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
      <section class="panel stack" aria-label="Cấu hình quét tín hiệu Live">
        <div class="panel-header">
          <h2 class="panel-title"><i data-lucide="radio"></i> Quét Tín Hiệu Đánh Tay</h2>
        </div>

        <div class="field">
          <label for="ls-mode">Nguồn tín hiệu</label>
          <select id="ls-mode" class="input-select">
            <option value="POLICY_MAP" ${cfg.mode === "POLICY_MAP" ? "selected" : ""}>RegimePolicyMap (Tự chọn chiến lược theo chế độ)</option>
            <option value="SINGLE_STRATEGY" ${cfg.mode === "SINGLE_STRATEGY" ? "selected" : ""}>Chiến lược đơn lẻ (1 trong 15 built-in)</option>
          </select>
        </div>

        <div id="ls-policy-box" class="stack">
          <div class="dataset-meta" id="ls-policy-status"></div>
          <label for="ls-policy-file" class="btn btn-secondary btn-sm btn-full" style="cursor:pointer; justify-content:center;">
            <i data-lucide="upload"></i>
            <span>Nạp file RegimePolicyMap (.json)</span>
          </label>
          <input type="file" id="ls-policy-file" accept=".json" class="sr-only" />
          <div class="field">
            <label for="ls-transition">Chính sách chuyển lệnh</label>
            <select id="ls-transition" class="input-select">
              <option value="HOLD_UNTIL_EXIT" ${cfg.transition === "HOLD_UNTIL_EXIT" ? "selected" : ""}>HOLD_UNTIL_EXIT</option>
              <option value="CLOSE_ON_SWITCH" ${cfg.transition === "CLOSE_ON_SWITCH" ? "selected" : ""}>CLOSE_ON_SWITCH</option>
            </select>
          </div>
        </div>

        <div id="ls-single-box" class="field">
          <label for="ls-strategy">Chiến lược quét tín hiệu</label>
          <select id="ls-strategy" class="input-select">${stratOptionsHtml}</select>
        </div>

        <div class="panel-header" style="margin-top:4px; margin-bottom:2px;">
          <h3 class="panel-title"><i data-lucide="shield-check"></i> Mức SL / TP Dự Kiến</h3>
        </div>
        <div class="grid-2">
          <div class="field">
            <label for="ls-sl">Stop Loss (%)</label>
            <input id="ls-sl" type="number" class="input-text" value="${escHtml(cfg.sl)}" min="0.05" max="50" step="0.1" />
          </div>
          <div class="field">
            <label for="ls-tp">Take Profit (%)</label>
            <input id="ls-tp" type="number" class="input-text" value="${escHtml(cfg.tp)}" min="0.05" max="100" step="0.1" />
          </div>
        </div>

        <label class="checkbox-row">
          <input id="ls-refresh-mt5" type="checkbox" ${cfg.refreshMt5 ? "checked" : ""} />
          <span>Kéo nến mới nhất từ MT5 trước khi quét (SQLite)</span>
        </label>

        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
          <label class="checkbox-row" style="margin:0;">
            <input id="ls-sound-alert" type="checkbox" ${cfg.soundAlert ? "checked" : ""} />
            <span>Phát chuông khi có kèo BUY / SELL / EXIT</span>
          </label>
          <button type="button" id="ls-test-sound" class="btn btn-secondary btn-sm" title="Nghe thử chuông báo">
            <i data-lucide="volume-2"></i>
            <span>Thử</span>
          </button>
        </div>

        <div class="field">
          <label for="ls-interval">Tự động quét định kỳ (chạy nền khi chuyển tab)</label>
          <select id="ls-interval" class="input-select">
            <option value="0" ${cfg.interval === 0 ? "selected" : ""}>Tắt (Chỉ quét khi bấm nút)</option>
            <option value="60" ${cfg.interval === 60 ? "selected" : ""}>Mỗi 1 phút</option>
            <option value="300" ${cfg.interval === 300 ? "selected" : ""}>Mỗi 5 phút</option>
            <option value="900" ${cfg.interval === 900 ? "selected" : ""}>Mỗi 15 phút (M15)</option>
          </select>
        </div>

        <div id="ls-auto-status" style="display:none; padding:10px 12px; border-radius:8px; border:1px solid rgba(34,197,94,0.4); background:rgba(34,197,94,0.10); font-size:12.5px;"></div>

        <button type="button" id="ls-scan-btn" class="btn btn-primary btn-full">
          <i data-lucide="radar"></i>
          <span>Quét Tín Hiệu Ngay</span>
        </button>

        <div class="grid-2">
          <button type="button" id="ls-stop-btn" class="btn btn-danger btn-full" disabled>
            <i data-lucide="square"></i>
            <span>Dừng Quét</span>
          </button>
          <button type="button" id="ls-reset-btn" class="btn btn-secondary btn-full">
            <i data-lucide="rotate-ccw"></i>
            <span>Reset</span>
          </button>
        </div>
      </section>

      <section class="stack" aria-label="Kết quả tín hiệu Live">
        <div id="ls-signal-hero" class="panel">
          <div class="empty-state">
            <i data-lucide="radio"></i>
            <div>Nhấn <strong>Quét Tín Hiệu Ngay</strong> (hoặc <kbd>Ctrl+Enter</kbd>) để kiểm tra trạng thái thị trường và kèo BUY / SELL tại cây nến đóng gần nhất.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="candlestick-chart"></i> Biểu Đồ 180 Nến Gần Nhất + Regime Ribbon &amp; Tín Hiệu</h2>
            <div class="chart-toolbar" id="ls-ohlc-toolbar">
              <span class="badge badge-pass">BULL</span>
              <span class="badge badge-warn">SIDEWAYS</span>
              <span class="badge badge-fail">BEAR</span>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="in">+</button>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="out">-</button>
              <button type="button" class="btn btn-secondary btn-sm" data-zoom="reset">Reset</button>
            </div>
          </div>
          <div id="ls-ohlc-chart" class="chart-box">
            <div class="empty-state">Chưa có dữ liệu biểu đồ.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="list"></i> 15 Tín Hiệu Gần Nhất</h2>
            <span class="label-xs">MỚI NHẤT Ở TRÊN CÙNG</span>
          </div>
          <div id="ls-recent-wrap" class="table-wrap">
            <div class="empty-state">Chưa có tín hiệu nào được quét.</div>
          </div>
        </div>
      </section>
    </div>
  `;

  const modeEl = root.querySelector("#ls-mode");
  const policyBox = root.querySelector("#ls-policy-box");
  const singleBox = root.querySelector("#ls-single-box");
  const policyStatusEl = root.querySelector("#ls-policy-status");
  const policyFileEl = root.querySelector("#ls-policy-file");
  const transitionEl = root.querySelector("#ls-transition");
  const strategyEl = root.querySelector("#ls-strategy");
  const slEl = root.querySelector("#ls-sl");
  const tpEl = root.querySelector("#ls-tp");
  const refreshMt5El = root.querySelector("#ls-refresh-mt5");
  const soundAlertEl = root.querySelector("#ls-sound-alert");
  const testSoundBtn = root.querySelector("#ls-test-sound");
  const intervalEl = root.querySelector("#ls-interval");
  const autoStatusEl = root.querySelector("#ls-auto-status");
  const scanBtn = root.querySelector("#ls-scan-btn");
  const stopBtn = root.querySelector("#ls-stop-btn");
  const resetBtn = root.querySelector("#ls-reset-btn");

  function syncModeUI() {
    const isPolicy = modeEl.value === "POLICY_MAP";
    policyBox.style.display = isPolicy ? "flex" : "none";
    singleBox.style.display = isPolicy ? "none" : "block";

    if (ctx.state.uploadedPolicyMap) {
      policyStatusEl.innerHTML = `<span class="badge badge-pass">FILE JSON</span> Đang dùng: <strong>${escHtml(ctx.state.uploadedPolicyName || "policy.json")}</strong>`;
    } else if (ctx.state.lastRegime && ctx.state.lastRegime.policy_map) {
      policyStatusEl.innerHTML = `<span class="badge badge-pass">TỪ TAB REGIME</span> Đang dùng PolicyMap vừa huấn luyện.`;
    } else {
      policyStatusEl.innerHTML = `<span class="badge badge-warn">CHƯA CÓ POLICY</span> Hãy nạp file <code>.json</code> hoặc chạy Tab Regime Auto-Bot trước (hoặc đổi sang <em>Chiến lược đơn lẻ</em>).`;
    }
  }

  function syncButtons() {
    const rt = liveStore.runtime;
    scanBtn.disabled = !!rt.activeController;
    stopBtn.disabled = !(rt.activeController || rt.autoTimer);
    if (intervalEl.value !== String(liveStore.config.interval)) {
      intervalEl.value = String(liveStore.config.interval);
    }
  }

  function renderAutoStatus() {
    const rt = liveStore.runtime;
    const sec = liveStore.config.interval || 0;
    if (!rt.autoTimer || sec <= 0) {
      autoStatusEl.style.display = "none";
      autoStatusEl.innerHTML = "";
      return;
    }
    const label = sec >= 60 ? `${sec / 60} phút` : `${sec} giây`;
    const isScanningNow = !!rt.activeController;
    const countdownText = isScanningNow ? "Đang quét..." : fmtCountdown(rt.nextScanAt - Date.now());
    autoStatusEl.style.display = "block";
    autoStatusEl.innerHTML = `
      <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
        <span style="display:inline-flex; align-items:center; gap:7px; font-weight:700; color:#4ADE80;">
          <span class="status-dot" style="background:#22C55E; box-shadow:0 0 8px #22C55E;"></span>
          AUTO-SCAN ĐANG CHẠY NỀN (${escHtml(label)})
        </span>
        <span class="mono" style="font-weight:700; color:#F8FAFC;">${escHtml(countdownText)}</span>
      </div>
      <div class="mono" style="margin-top:4px; font-size:11.5px; color:var(--text-muted); display:flex; justify-content:space-between;">
        <span>Lần quét gần nhất: ${escHtml(rt.lastScanClock || "Chưa có")}</span>
        <span>Đã quét: ${rt.scanCount} lần</span>
      </div>
    `;
  }

  function clearCharts() {
    while (disposers.length) {
      try {
        disposers.pop()();
      } catch (_) {}
    }
  }

  function renderResult(data) {
    clearCharts();
    const sig = data.signal || {};
    const vis = actionVisual(sig.action);
    const plan = sig.trade_plan || null;
    const mt5 = data.mt5_refresh || {};
    const mt5Note = mt5.attempted
      ? mt5.ok
        ? `<span class="badge badge-pass">MT5 ĐÃ CẬP NHẬT</span>`
        : `<span class="badge badge-warn" title="${escHtml(mt5.error || "")}">MT5 BỎ QUA (DÙNG DỮ LIỆU SQLITE)</span>`
      : "";

    const planHtml = plan
      ? `
        <div class="kpi-grid" style="margin-top:14px;">
          <div class="kpi-card">
            <span class="kpi-label">Giá Vào Tham Khảo (Entry)</span>
            <span class="kpi-value mono">${fmtNum(plan.entry_price, 2)}</span>
            <span class="kpi-sub">Giá đóng nến: ${fmtNum(plan.current_price, 2)}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Stop Loss (${fmtNum(plan.stop_loss_pct, 2)}%)</span>
            <span class="kpi-value neg mono">${plan.stop_loss_price != null ? fmtNum(plan.stop_loss_price, 2) : "—"}</span>
            <span class="kpi-sub">${plan.sl_distance != null ? `Khoảng cách ±${fmtNum(plan.sl_distance, 2)} giá` : "Chưa đặt"}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Take Profit (${fmtNum(plan.take_profit_pct, 2)}%)</span>
            <span class="kpi-value pos mono">${plan.take_profit_price != null ? fmtNum(plan.take_profit_price, 2) : "—"}</span>
            <span class="kpi-sub">${plan.tp_distance != null ? `Khoảng cách ±${fmtNum(plan.tp_distance, 2)} giá` : "Chưa đặt"}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Tỷ Lệ Rủi Ro / Lợi Nhuận</span>
            <span class="kpi-value mono">${plan.rr_ratio != null ? `1 : ${fmtNum(plan.rr_ratio, 2)}` : "—"}</span>
            <span class="kpi-sub">${sig.open_position ? `PnL tạm: ${fmtNum(sig.open_position.unrealized_pnl_pct, 2)}%` : "Kèo mới tại nến đóng"}</span>
          </div>
        </div>
      `
      : "";

    root.querySelector("#ls-signal-hero").innerHTML = `
      <div style="border-left:4px solid ${vis.border}; background:${vis.bg}; padding:16px 18px; border-radius:10px;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px;">
          <div>
            <div class="label-xs" style="margin-bottom:4px;">TÍN HIỆU TẠI NẾN ĐÓNG GẦN NHẤT · ${escHtml(data.dataset_id)}</div>
            <div style="font-size:24px; font-weight:700; color:${vis.text}; letter-spacing:-0.01em;">
              ${escHtml(sig.action_label || "CHỜ TÍN HIỆU")}
            </div>
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
            <span class="badge ${regimeBadgeClass(sig.regime)}">${escHtml(sig.regime || "UNKNOWN")}</span>
            <span class="badge badge-info mono">${escHtml(sig.strategy_name || "CASH")}</span>
            ${mt5Note}
          </div>
        </div>
        <p style="margin:10px 0 0; font-size:14px; color:var(--text-secondary);">${escHtml(sig.explanation || "")}</p>
        <div style="margin-top:10px; display:flex; flex-wrap:wrap; gap:16px; font-size:12.5px; color:var(--text-muted);" class="mono">
          <span>Nến đóng: <strong>${escHtml((sig.bar_time || "").slice(0, 19).replace("T", " "))}</strong></span>
          <span>Close: <strong>${fmtNum(sig.bar_close, 2)}</strong></span>
          <span>Quét ${data.bars_scanned} nến (${data.duration_ms}ms)</span>
        </div>
        ${planHtml}
      </div>
    `;

    const ohlcRes = renderOhlcChart(root.querySelector("#ls-ohlc-chart"), {
      candles: data.candles,
      markers: data.markers,
      regimeSeries: data.regime_series,
    });
    bindZoomControls(root.querySelector("#ls-ohlc-toolbar"), ohlcRes.chart);
    disposers.push(ohlcRes.dispose);

    const recent = data.recent_signals || [];
    root.querySelector("#ls-recent-wrap").innerHTML = recent.length
      ? `
        <table class="data-table">
          <thead>
            <tr>
              <th>Thời Gian Nến</th>
              <th>Tín Hiệu</th>
              <th>Giá Đóng</th>
              <th>Chế Độ Thị Trường</th>
              <th>Chiến Lược</th>
            </tr>
          </thead>
          <tbody>
            ${recent
              .map((s) => {
                const st = String(s.signal_type || "").toUpperCase();
                const cls = st.includes("BUY") || st.includes("LONG") ? "badge-pass" : st.includes("SELL") || st.includes("SHORT") ? "badge-fail" : "badge-warn";
                return `
                  <tr>
                    <td class="num">${escHtml((s.time || "").slice(0, 19).replace("T", " "))}</td>
                    <td><span class="badge ${cls}">${escHtml(st)}</span></td>
                    <td class="num">${fmtNum(s.price, 2)}</td>
                    <td><span class="badge ${regimeBadgeClass(s.regime)}">${escHtml(s.regime)}</span></td>
                    <td class="mono">${escHtml(s.strategy)}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      `
      : `<div class="empty-state">Không có tín hiệu nào phát sinh trong ${data.bars_scanned} nến gần nhất.</div>`;

    renderIcons();
  }

  function resetView() {
    stopBackgroundScan(true);
    ctx.state.lastLiveSignal = null;
    liveStore.runtime.scanCount = 0;
    liveStore.runtime.lastScanClock = "";
    liveStore.runtime.lastAlertKey = "";
    liveStore.config.sl = "0.5";
    liveStore.config.tp = "1.25";
    liveStore.config.transition = "HOLD_UNTIL_EXIT";
    liveStore.config.refreshMt5 = true;
    liveStore.config.soundAlert = true;
    liveStore.config.interval = 0;
    clearCharts();
    slEl.value = "0.5";
    tpEl.value = "1.25";
    transitionEl.value = "HOLD_UNTIL_EXIT";
    refreshMt5El.checked = true;
    soundAlertEl.checked = true;
    intervalEl.value = "0";
    root.querySelector("#ls-signal-hero").innerHTML = `<div class="empty-state"><i data-lucide="radio"></i><div>Nhấn <strong>Quét Tín Hiệu Ngay</strong> (hoặc <kbd>Ctrl+Enter</kbd>) để kiểm tra trạng thái thị trường và kèo BUY / SELL tại cây nến đóng gần nhất.</div></div>`;
    root.querySelector("#ls-ohlc-chart").innerHTML = `<div class="empty-state">Chưa có dữ liệu biểu đồ.</div>`;
    root.querySelector("#ls-recent-wrap").innerHTML = `<div class="empty-state">Chưa có tín hiệu nào được quét.</div>`;
    syncModeUI();
    syncButtons();
    renderAutoStatus();
    renderIcons();
    ctx.toast("Đã reset cấu hình & kết quả Live Signal về mặc định.", "info");
  }

  // Persist every input change immediately into liveStore.config
  modeEl.addEventListener("change", () => {
    liveStore.config.mode = modeEl.value;
    syncModeUI();
  });
  transitionEl.addEventListener("change", () => {
    liveStore.config.transition = transitionEl.value;
  });
  strategyEl.addEventListener("change", () => {
    liveStore.config.strategy = strategyEl.value;
  });
  slEl.addEventListener("input", () => {
    liveStore.config.sl = slEl.value;
  });
  tpEl.addEventListener("input", () => {
    liveStore.config.tp = tpEl.value;
  });
  refreshMt5El.addEventListener("change", () => {
    liveStore.config.refreshMt5 = refreshMt5El.checked;
  });
  soundAlertEl.addEventListener("change", () => {
    liveStore.config.soundAlert = soundAlertEl.checked;
  });
  intervalEl.addEventListener("change", () => {
    getAudioContext();
    setAutoScanInterval(intervalEl.value, true);
  });
  scanBtn.addEventListener("click", () => {
    getAudioContext();
    runLiveScan();
  });
  testSoundBtn.addEventListener("click", () => {
    const ok = playSignalChime("BUY");
    ctx.toast(ok ? "Đã phát chuông thử (âm thanh đã sẵn sàng)." : "Trình duyệt không hỗ trợ Web Audio.", ok ? "info" : "error");
  });
  stopBtn.addEventListener("click", () => stopBackgroundScan(false));
  resetBtn.addEventListener("click", resetView);

  policyFileEl.addEventListener("change", async () => {
    const f = policyFileEl.files && policyFileEl.files[0];
    if (!f) return;
    try {
      const parsed = JSON.parse(await f.text());
      if (!parsed || typeof parsed !== "object" || !parsed.policy_by_regime) {
        throw new Error("File JSON không đúng định dạng RegimePolicyMap (thiếu policy_by_regime).");
      }
      ctx.state.uploadedPolicyMap = parsed;
      ctx.state.uploadedPolicyName = f.name;
      syncModeUI();
      ctx.toast(`Đã nạp PolicyMap từ '${f.name}'.`, "success");
    } catch (err) {
      ctx.toast(err.message, "error");
    } finally {
      policyFileEl.value = "";
    }
  });

  // Attach this mounted view to the persistent background store
  liveStore.activeView = { renderResult, renderAutoStatus, syncButtons };
  uiCountdownTimer = setInterval(renderAutoStatus, 1000);

  syncModeUI();
  syncButtons();
  renderAutoStatus();
  renderIcons();
  if (ctx.state.lastLiveSignal) {
    renderResult(ctx.state.lastLiveSignal);
  }
  if (liveStore.runtime.activeController) {
    ctx.setBusy(true, "Đang quét tín hiệu mới nhất...");
  }

  ctx.setRunShortcut(() => {
    getAudioContext();
    runLiveScan();
  });

  // On tab switch: ONLY detach UI & charts — keep config, Auto-Scan timer, and in-flight scan running!
  return () => {
    if (uiCountdownTimer) {
      clearInterval(uiCountdownTimer);
      uiCountdownTimer = null;
    }
    liveStore.activeView = null;
    clearCharts();
    ctx.setRunShortcut(null);
  };
}
