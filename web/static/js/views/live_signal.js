/**
 * View: Live Signal Monitor (Manual Trading Signal Scanner)
 * Persists configuration & keeps background Auto-Scan / sound alerts running across tab switches.
 */
import { apiDelete, apiGet, apiPost, escHtml, fmtNum, fmtPct, isAbortError, renderIcons } from "../api.js";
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
    case "NEWS_GUARD":
      return { border: "#EF4444", bg: "rgba(239, 68, 68, 0.16)", badge: "badge-fail", text: "#FCA5A5" };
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
    policySource: "", // policy_id from Vault, "__SESSION__", or "__UPLOAD__"
    transition: "HOLD_UNTIL_EXIT",
    strategy: null,
    sl: "0.45",
    tp: "1.1",
    useAtrSlTp: false,
    refreshMt5: true,
    soundAlert: true,
    sendTelegram: true,
    enableNewsGuard: true,
    newsBeforeMin: "30",
    newsAfterMin: "20",
    interval: 0,
  },
  vaultPolicies: [],
  newsBrief: null,
  telegramStatus: null,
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
  const selectedSource = cfg.policySource || ctx.state.selectedPolicyId || "";
  const isVaultPolicy = selectedSource.startsWith("POL-");

  if (cfg.mode === "POLICY_MAP" && !isVaultPolicy && !pm) {
    ctx.toast(
      "Chưa có RegimePolicyMap. Hãy chọn 1 Policy trong Kho Lưu Trữ, chạy Tab Regime Auto-Bot trước, hoặc chọn 'Chiến lược đơn lẻ'.",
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
    const slPct = (parseFloat(cfg.sl) || 0.45) / 100.0;
    const tpPct = (parseFloat(cfg.tp) || 1.1) / 100.0;
    const payload = {
      dataset_id: ctx.state.datasetId,
      mode: cfg.mode,
      refresh_mt5: !!cfg.refreshMt5,
      send_telegram: !!cfg.sendTelegram,
      enable_news_guard: !!cfg.enableNewsGuard,
      news_before_min: parseInt(cfg.newsBeforeMin, 10) || 30,
      news_after_min: parseInt(cfg.newsAfterMin, 10) || 20,
      transition_policy: cfg.transition || "HOLD_UNTIL_EXIT",
      engine_config: {
        stop_loss_pct: slPct,
        take_profit_pct: tpPct,
        use_atr_sl_tp: !!cfg.useAtrSlTp,
        fee_rate: 0.00015,
        slippage_rate: 0.0001,
      },
    };
    if (cfg.mode === "POLICY_MAP") {
      if (isVaultPolicy) {
        payload.policy_id = selectedSource;
      } else {
        payload.policy_map = pm;
      }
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

    const tgInfo = resp.data?.telegram || null;
    if (tgInfo && tgInfo.sent) {
      ctx.toast("Đã gửi cảnh báo Telegram về điện thoại!", "success");
    } else if (tgInfo && tgInfo.error && liveStore.activeView) {
      ctx.toast(`Lỗi gửi Telegram: ${tgInfo.error}`, "error");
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
          <div class="field">
            <label for="ls-vault-select">Kho Regime Policy Đã Lưu</label>
            <div style="display:flex; gap:6px; align-items:center;">
              <select id="ls-vault-select" class="input-select" style="flex:1;"></select>
              <button type="button" id="ls-vault-refresh" class="btn btn-secondary btn-sm" title="Làm mới kho Policy">
                <i data-lucide="refresh-cw"></i>
              </button>
              <button type="button" id="ls-vault-delete" class="btn btn-danger btn-sm" title="Xóa Policy đang chọn khỏi kho" disabled>
                <i data-lucide="trash-2"></i>
              </button>
            </div>
          </div>
          <div class="dataset-meta" id="ls-policy-status"></div>
          <label for="ls-policy-file" class="btn btn-secondary btn-sm btn-full" style="cursor:pointer; justify-content:center;">
            <i data-lucide="upload"></i>
            <span>Hoặc nạp file .json từ máy (tuỳ chọn)</span>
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
          <input id="ls-use-atr" type="checkbox" ${cfg.useAtrSlTp ? "checked" : ""} />
          <span>SL/TP động ATR</span>
        </label>

        <label class="checkbox-row">
          <input id="ls-refresh-mt5" type="checkbox" ${cfg.refreshMt5 ? "checked" : ""} />
          <span>Kéo nến mới nhất từ MT5 trước khi quét (SQLite)</span>
        </label>

        <label class="checkbox-row">
          <input id="ls-news-guard" type="checkbox" ${cfg.enableNewsGuard ? "checked" : ""} />
          <span>Bật News Guard (Khóa vào lệnh sát giờ tin đỏ USD)</span>
        </label>
        <div class="grid-2">
          <div class="field">
            <label for="ls-news-before">Khóa trước tin (phút)</label>
            <input id="ls-news-before" type="number" class="input-text" value="${escHtml(cfg.newsBeforeMin)}" min="0" max="180" step="5" />
          </div>
          <div class="field">
            <label for="ls-news-after">Khóa sau tin (phút)</label>
            <input id="ls-news-after" type="number" class="input-text" value="${escHtml(cfg.newsAfterMin)}" min="0" max="180" step="5" />
          </div>
        </div>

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

        <div style="display:flex; align-items:center; justify-content:space-between; gap:6px; flex-wrap:wrap;">
          <label class="checkbox-row" style="margin:0;">
            <input id="ls-send-telegram" type="checkbox" ${cfg.sendTelegram ? "checked" : ""} />
            <span>Bắn thông báo về Telegram ngay khi có kèo</span>
          </label>
          <div style="display:flex; gap:4px; align-items:center;">
            <span id="ls-tg-status" class="badge badge-warn" style="font-size:10px;">CHƯA CÀI</span>
            <button type="button" id="ls-tg-setup-btn" class="btn btn-secondary btn-sm" title="Cấu hình Bot Token &amp; Chat ID nội bộ">
              <i data-lucide="send"></i>
              <span>Cài</span>
            </button>
            <button type="button" id="ls-tg-test-btn" class="btn btn-secondary btn-sm" title="Gửi tin nhắn thử tới Telegram">
              <span>Test</span>
            </button>
          </div>
        </div>
        <div id="ls-tg-box" style="display:none; padding:10px 12px; border-radius:8px; border:1px solid var(--border); background:rgba(15,23,42,0.5); gap:8px;" class="stack">
          <div style="font-size:12px; color:var(--text-muted);">
            Lưu cục bộ trên máy này (không push lên GitHub). Khi web quét ra kèo MT5 sẽ bắn về Telegram sau ~1 giây.
          </div>
          <div class="field" style="margin:0;">
            <label for="ls-tg-token">Telegram Bot Token</label>
            <input id="ls-tg-token" type="password" class="input-text" placeholder="123456:ABC-DEF... (để trống nếu giữ nguyên)" />
          </div>
          <div class="field" style="margin:0;">
            <label for="ls-tg-chat">Telegram Chat ID</label>
            <input id="ls-tg-chat" type="text" class="input-text" placeholder="VD: 5912345678" />
          </div>
          <button type="button" id="ls-tg-save-btn" class="btn btn-primary btn-sm btn-full">
            <i data-lucide="save"></i>
            <span>Lưu cấu hình Telegram</span>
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
        <div id="ls-news-banner" style="display:none;"></div>

        <div id="ls-signal-hero" class="panel">
          <div class="empty-state">
            <i data-lucide="radio"></i>
            <div>Nhấn <strong>Quét Tín Hiệu Ngay</strong> (hoặc <kbd>Ctrl+Enter</kbd>) để kiểm tra trạng thái thị trường và kèo BUY / SELL tại cây nến đóng gần nhất.</div>
          </div>
        </div>

        <div id="ls-analysis-panel" class="panel" style="display:none;"></div>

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

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="newspaper"></i> Lịch Tin Đỏ USD &amp; Bản Tin Vàng XAUUSD Hôm Nay</h2>
            <div class="row" style="gap:8px;">
              <span id="ls-news-sentiment-badge"></span>
              <button type="button" id="ls-news-refresh" class="btn btn-secondary btn-sm">
                <i data-lucide="refresh-cw"></i> Cập Nhật Tin
              </button>
            </div>
          </div>
          <div id="ls-news-body" class="stack">
            <div class="empty-state">Đang tải lịch tin kinh tế USD &amp; tin nóng XAUUSD...</div>
          </div>
        </div>
      </section>
    </div>
  `;

  const modeEl = root.querySelector("#ls-mode");
  const policyBox = root.querySelector("#ls-policy-box");
  const singleBox = root.querySelector("#ls-single-box");
  const vaultSelectEl = root.querySelector("#ls-vault-select");
  const vaultRefreshBtn = root.querySelector("#ls-vault-refresh");
  const vaultDeleteBtn = root.querySelector("#ls-vault-delete");
  const policyStatusEl = root.querySelector("#ls-policy-status");
  const policyFileEl = root.querySelector("#ls-policy-file");
  const analysisPanelEl = root.querySelector("#ls-analysis-panel");
  const transitionEl = root.querySelector("#ls-transition");
  const strategyEl = root.querySelector("#ls-strategy");
  const slEl = root.querySelector("#ls-sl");
  const tpEl = root.querySelector("#ls-tp");
  const useAtrEl = root.querySelector("#ls-use-atr");
  const refreshMt5El = root.querySelector("#ls-refresh-mt5");
  const newsGuardEl = root.querySelector("#ls-news-guard");
  const newsBeforeEl = root.querySelector("#ls-news-before");
  const newsAfterEl = root.querySelector("#ls-news-after");
  const newsBannerEl = root.querySelector("#ls-news-banner");
  const newsBodyEl = root.querySelector("#ls-news-body");
  const newsSentimentBadgeEl = root.querySelector("#ls-news-sentiment-badge");
  const newsRefreshBtn = root.querySelector("#ls-news-refresh");
  const soundAlertEl = root.querySelector("#ls-sound-alert");
  const testSoundBtn = root.querySelector("#ls-test-sound");
  const sendTelegramEl = root.querySelector("#ls-send-telegram");
  const tgStatusEl = root.querySelector("#ls-tg-status");
  const tgSetupBtn = root.querySelector("#ls-tg-setup-btn");
  const tgTestBtn = root.querySelector("#ls-tg-test-btn");
  const tgBoxEl = root.querySelector("#ls-tg-box");
  const tgTokenEl = root.querySelector("#ls-tg-token");
  const tgChatEl = root.querySelector("#ls-tg-chat");
  const tgSaveBtn = root.querySelector("#ls-tg-save-btn");
  const intervalEl = root.querySelector("#ls-interval");
  const autoStatusEl = root.querySelector("#ls-auto-status");
  const scanBtn = root.querySelector("#ls-scan-btn");
  const stopBtn = root.querySelector("#ls-stop-btn");
  const resetBtn = root.querySelector("#ls-reset-btn");

  function renderVaultOptions() {
    const policies = liveStore.vaultPolicies || [];
    const opts = [];
    for (const p of policies) {
      const oos = p.oos_summary || {};
      const ret = Number(oos.total_return_pct || 0);
      const pf = Number(oos.profit_factor || 0);
      opts.push({
        value: p.policy_id,
        label: `${p.name} (OOS ${fmtPct(ret)} · PF ${fmtNum(pf, 2)} · ${p.active_regimes}/${p.total_regimes})`,
      });
    }
    if (ctx.state.lastRegime && ctx.state.lastRegime.policy_map) {
      opts.push({ value: "__SESSION__", label: "Policy vừa huấn luyện ở Tab Regime (chưa lưu kho)" });
    }
    if (ctx.state.uploadedPolicyMap) {
      opts.push({ value: "__UPLOAD__", label: `File JSON ngoài: ${ctx.state.uploadedPolicyName || "policy.json"}` });
    }
    if (!opts.length) {
      vaultSelectEl.innerHTML = `<option value="">— Kho Policy đang trống —</option>`;
      liveStore.config.policySource = "";
      vaultDeleteBtn.disabled = true;
      return;
    }

    let desired = ctx.state.selectedPolicyId || liveStore.config.policySource || opts[0].value;
    if (!opts.some((o) => o.value === desired)) {
      desired = opts[0].value;
    }
    liveStore.config.policySource = desired;
    if (desired.startsWith("POL-")) {
      ctx.state.selectedPolicyId = desired;
    }
    vaultSelectEl.innerHTML = opts
      .map((o) => `<option value="${escHtml(o.value)}" ${o.value === desired ? "selected" : ""}>${escHtml(o.label)}</option>`)
      .join("");
    vaultDeleteBtn.disabled = !desired.startsWith("POL-");
  }

  async function loadVaultPolicies(silent = true) {
    try {
      const resp = await apiGet("/api/policies");
      liveStore.vaultPolicies = resp.policies || [];
      if (liveStore.vaultPolicies.length && (!liveStore.config.mode || ctx.state.selectedPolicyId)) {
        liveStore.config.mode = "POLICY_MAP";
        modeEl.value = "POLICY_MAP";
      }
      renderVaultOptions();
      if (liveStore.telegramStatus) {
    renderTelegramStatus(liveStore.telegramStatus);
  }
  loadTelegramConfig();
  syncModeUI();
      if (!silent) ctx.toast(`Đã tải ${liveStore.vaultPolicies.length} Policy từ kho lưu trữ.`, "info");
    } catch (err) {
      if (!silent) ctx.toast(err.message, "error");
    }
  }

  function renderNewsBrief(brief) {
    if (!brief) return;
    liveStore.newsBrief = brief;
    const guard = brief.news_guard || {};
    const sent = brief.sentiment_summary || {};
    const events = brief.calendar_events || [];
    const headlines = brief.headlines || [];

    // 1. Top News Guard Banner
    if (guard.status === "ACTIVE_LOCK") {
      newsBannerEl.style.display = "block";
      newsBannerEl.innerHTML = `
        <div style="padding:12px 16px; border-radius:10px; border:1px solid rgba(239,68,68,0.65); background:rgba(239,68,68,0.16); color:#FCA5A5; font-size:13.5px;">
          <strong>⚠️ CẢNH BÁO BÃO TIN ĐỎ USD:</strong> ${escHtml(guard.message || "")}
        </div>
      `;
    } else if (guard.status === "UPCOMING_WARN") {
      newsBannerEl.style.display = "block";
      newsBannerEl.innerHTML = `
        <div style="padding:12px 16px; border-radius:10px; border:1px solid rgba(245,158,11,0.65); background:rgba(245,158,11,0.14); color:#FCD34D; font-size:13.5px;">
          <strong>⏳ SẮP CÓ TIN ĐỎ USD:</strong> ${escHtml(guard.message || "")}
        </div>
      `;
    } else {
      newsBannerEl.style.display = "none";
      newsBannerEl.innerHTML = "";
    }

    // 2. Sentiment summary badge
    const sCls = sent.net_score > 0 ? "badge-pass" : sent.net_score < 0 ? "badge-fail" : "badge-warn";
    newsSentimentBadgeEl.innerHTML = `<span class="badge ${sCls}">${escHtml(sent.label || "TRUNG TÍNH")}</span>`;

    // 3. Calendar table + Headlines list
    const calHtml = events.length
      ? `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Giờ VN (UTC+7)</th>
                <th>Mức Độ</th>
                <th>Sự Kiện USD</th>
                <th>Dự Báo</th>
                <th>Kỳ Trước</th>
              </tr>
            </thead>
            <tbody>
              ${events
                .slice(0, 12)
                .map((ev) => {
                  const isHi = String(ev.impact || "").toUpperCase() === "HIGH";
                  return `
                    <tr>
                      <td class="num">${escHtml(ev.time_vn || "")}</td>
                      <td><span class="badge ${isHi ? "badge-fail" : "badge-warn"}">${isHi ? "ĐỎ (HIGH)" : "CAM (MED)"}</span></td>
                      <td><strong>${escHtml(ev.title)}</strong></td>
                      <td class="num">${escHtml(ev.forecast || "—")}</td>
                      <td class="num">${escHtml(ev.previous || "—")}</td>
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      `
      : `<div class="dataset-meta">Không có sự kiện USD High/Medium nào trong tuần này.</div>`;

    const headHtml = headlines.length
      ? `
        <div class="stack" style="gap:6px;">
          <div class="label-xs">TIN NÓNG XAUUSD MỚI NHẤT (CẬP NHẬT: ${escHtml(brief.fetched_at || "")})</div>
          ${headlines
            .map((h) => {
              const cls = h.sentiment === "BULLISH" ? "badge-pass" : h.sentiment === "BEARISH" ? "badge-fail" : "badge-muted";
              const lbl = h.sentiment === "BULLISH" ? "HỖ TRỢ TĂNG" : h.sentiment === "BEARISH" ? "ÁP LỰC GIẢM" : "TRUNG TÍNH";
              return `
                <div style="display:flex; align-items:flex-start; justify-content:space-between; gap:10px; padding:8px 10px; border-radius:8px; background:rgba(30,41,59,0.45); border:1px solid var(--color-border);">
                  <div style="font-size:13px;">
                    <a href="${escHtml(h.link)}" target="_blank" rel="noopener noreferrer" style="color:var(--text-primary); text-decoration:none; font-weight:500;">
                      ${escHtml(h.title)}
                    </a>
                    <div class="mono" style="font-size:11px; color:var(--text-muted); margin-top:2px;">
                      ${escHtml(h.source || "News")} · ${escHtml(h.time_vn || "")} VN
                    </div>
                  </div>
                  <span class="badge ${cls}" style="white-space:nowrap;">${lbl}</span>
                </div>
              `;
            })
            .join("")}
        </div>
      `
      : `<div class="dataset-meta">Chưa tải được tin nóng XAUUSD (kiểm tra kết nối mạng).</div>`;

    newsBodyEl.innerHTML = `
      <div class="dataset-meta" style="margin-bottom:4px;">${escHtml(guard.message || "")}</div>
      ${calHtml}
      ${headHtml}
    `;
    renderIcons();
  }

  async function loadNewsBrief(forceRefresh = false) {
    newsRefreshBtn.disabled = true;
    try {
      const bMin = parseInt(newsBeforeEl.value, 10) || 30;
      const aMin = parseInt(newsAfterEl.value, 10) || 20;
      const resp = await apiGet(`/api/news/xauusd?refresh=${forceRefresh ? 1 : 0}&before_min=${bMin}&after_min=${aMin}`);
      renderNewsBrief(resp.data);
      if (forceRefresh) ctx.toast("Đã cập nhật Lịch Tin Đỏ USD & Bản Tin Vàng mới nhất.", "success");
    } catch (err) {
      if (forceRefresh) ctx.toast(err.message, "error");
    } finally {
      newsRefreshBtn.disabled = false;
    }
  }

  function syncModeUI() {
    const isPolicy = modeEl.value === "POLICY_MAP";
    policyBox.style.display = isPolicy ? "flex" : "none";
    singleBox.style.display = isPolicy ? "none" : "block";

    const src = liveStore.config.policySource || "";
    vaultDeleteBtn.disabled = !src.startsWith("POL-");
    if (src.startsWith("POL-")) {
      const item = (liveStore.vaultPolicies || []).find((p) => p.policy_id === src);
      policyStatusEl.innerHTML = item
        ? `<span class="badge badge-pass">KHO POLICY</span> <strong>${escHtml(item.name)}</strong> · ${escHtml(item.dataset_id || "")}`
        : `<span class="badge badge-pass">KHO POLICY</span> Đang dùng mã <code>${escHtml(src)}</code>`;
    } else if (src === "__UPLOAD__" && ctx.state.uploadedPolicyMap) {
      policyStatusEl.innerHTML = `<span class="badge badge-pass">FILE JSON</span> Đang dùng: <strong>${escHtml(ctx.state.uploadedPolicyName || "policy.json")}</strong>`;
    } else if (src === "__SESSION__" && ctx.state.lastRegime && ctx.state.lastRegime.policy_map) {
      policyStatusEl.innerHTML = `<span class="badge badge-pass">TỪ TAB REGIME</span> Đang dùng PolicyMap vừa huấn luyện.`;
    } else {
      policyStatusEl.innerHTML = `<span class="badge badge-warn">CHƯA CÓ POLICY</span> Hãy vào <strong>Regime Auto-Bot</strong> bấm <em>Lưu Vào Kho Policy</em> (hoặc chọn <em>Chiến lược đơn lẻ</em>).`;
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
    const mlInfo = sig.meta_labeling || null;
    const mlBadge =
      mlInfo && mlInfo.enabled && mlInfo.prob_pct != null
        ? `<span class="badge ${mlInfo.blocked_latest ? "badge-warn" : "badge-pass"} mono" title="Ngưỡng ML ≥ ${fmtNum(mlInfo.min_prob_pct, 0)}%">ML: ${fmtNum(mlInfo.prob_pct, 1)}%</span>`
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
            ${mlBadge}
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

    const analysis = sig.analysis || null;
    if (analysis && Array.isArray(analysis.reasons)) {
      const ind = analysis.indicators || {};
      const statusBadge = (st) => {
        if (st === "PASS") return `<span class="badge badge-pass">ĐẠT</span>`;
        if (st === "WARN") return `<span class="badge badge-warn">LƯU Ý</span>`;
        return `<span class="badge badge-info">THÔNG TIN</span>`;
      };
      analysisPanelEl.style.display = "block";
      analysisPanelEl.innerHTML = `
        <div class="panel-header">
          <h2 class="panel-title"><i data-lucide="clipboard-check"></i> Bảng Phân Tích &amp; Kết Luận Lý Do Vào Lệnh</h2>
          <span class="label-xs">CHỈ BÁO TẠI NẾN ĐÓNG GẦN NHẤT</span>
        </div>
        <div style="padding:12px 14px; border-radius:8px; background:rgba(56,189,248,0.10); border-left:3px solid #38BDF8; margin-bottom:12px; font-size:13.5px; color:var(--text-primary);">
          ${escHtml(analysis.conclusion || "")}
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px;" class="mono">
          <span class="badge badge-info">EMA12: ${fmtNum(ind.ema12, 2)}</span>
          <span class="badge badge-info">EMA36: ${fmtNum(ind.ema36, 2)}</span>
          <span class="badge ${Number(ind.adx14) >= 20 ? "badge-pass" : "badge-warn"}">ADX(14): ${fmtNum(ind.adx14, 1)}</span>
          <span class="badge badge-info">RSI(14): ${fmtNum(ind.rsi14, 1)}</span>
          <span class="badge badge-info">ATR(14): ${fmtNum(ind.atr14, 2)} (${fmtNum(ind.atr_pct, 2)}%)</span>
          <span class="badge ${Number(ind.vol_ratio) >= 1 ? "badge-pass" : "badge-warn"}">Vol: ${fmtNum(ind.vol_ratio, 2)}× TB</span>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th style="width:22%;">Hạng Mục</th>
                <th style="width:18%;">Chỉ Số</th>
                <th style="width:12%;">Đánh Giá</th>
                <th>Giải Thích Chi Tiết</th>
              </tr>
            </thead>
            <tbody>
              ${analysis.reasons
                .map(
                  (r) => `
                  <tr>
                    <td><strong>${escHtml(r.title)}</strong></td>
                    <td class="mono">${escHtml(r.value)}</td>
                    <td>${statusBadge(r.status)}</td>
                    <td>${escHtml(r.detail)}</td>
                  </tr>
                `
                )
                .join("")}
            </tbody>
          </table>
        </div>
      `;
    } else {
      analysisPanelEl.style.display = "none";
      analysisPanelEl.innerHTML = "";
    }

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
    liveStore.config.useAtrSlTp = false;
    liveStore.config.transition = "HOLD_UNTIL_EXIT";
    liveStore.config.refreshMt5 = true;
    liveStore.config.soundAlert = true;
    liveStore.config.interval = 0;
    clearCharts();
    slEl.value = "0.5";
    tpEl.value = "1.25";
    useAtrEl.checked = false;
    transitionEl.value = "HOLD_UNTIL_EXIT";
    refreshMt5El.checked = true;
    soundAlertEl.checked = true;
    intervalEl.value = "0";
    root.querySelector("#ls-signal-hero").innerHTML = `<div class="empty-state"><i data-lucide="radio"></i><div>Nhấn <strong>Quét Tín Hiệu Ngay</strong> (hoặc <kbd>Ctrl+Enter</kbd>) để kiểm tra trạng thái thị trường và kèo BUY / SELL tại cây nến đóng gần nhất.</div></div>`;
    analysisPanelEl.style.display = "none";
    analysisPanelEl.innerHTML = "";
    root.querySelector("#ls-ohlc-chart").innerHTML = `<div class="empty-state">Chưa có dữ liệu biểu đồ.</div>`;
    root.querySelector("#ls-recent-wrap").innerHTML = `<div class="empty-state">Chưa có tín hiệu nào được quét.</div>`;
    if (liveStore.telegramStatus) {
    renderTelegramStatus(liveStore.telegramStatus);
  }
  loadTelegramConfig();
  syncModeUI();
    syncButtons();
    renderAutoStatus();
    renderIcons();
    ctx.toast("Đã reset cấu hình & kết quả Live Signal về mặc định.", "info");
  }

  // Persist every input change immediately into liveStore.config
  modeEl.addEventListener("change", () => {
    liveStore.config.mode = modeEl.value;
    if (liveStore.telegramStatus) {
    renderTelegramStatus(liveStore.telegramStatus);
  }
  loadTelegramConfig();
  syncModeUI();
  });
  vaultSelectEl.addEventListener("change", () => {
    liveStore.config.policySource = vaultSelectEl.value;
    if (vaultSelectEl.value.startsWith("POL-")) {
      ctx.state.selectedPolicyId = vaultSelectEl.value;
    }
    if (liveStore.telegramStatus) {
    renderTelegramStatus(liveStore.telegramStatus);
  }
  loadTelegramConfig();
  syncModeUI();
  });
  vaultRefreshBtn.addEventListener("click", () => loadVaultPolicies(false));
  vaultDeleteBtn.addEventListener("click", async () => {
    const pid = vaultSelectEl.value;
    if (!pid || !pid.startsWith("POL-")) return;
    if (!window.confirm("Bạn chắc chắn muốn xóa bản Regime Policy này khỏi kho lưu trữ?")) return;
    try {
      await apiDelete(`/api/policies/${pid}`);
      if (ctx.state.selectedPolicyId === pid) ctx.state.selectedPolicyId = "";
      if (liveStore.config.policySource === pid) liveStore.config.policySource = "";
      await loadVaultPolicies(true);
      ctx.toast("Đã xóa Policy khỏi kho lưu trữ.", "info");
    } catch (err) {
      ctx.toast(err.message, "error");
    }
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
  useAtrEl.addEventListener("change", () => {
    liveStore.config.useAtrSlTp = useAtrEl.checked;
  });
  refreshMt5El.addEventListener("change", () => {
    liveStore.config.refreshMt5 = refreshMt5El.checked;
  });
  newsGuardEl.addEventListener("change", () => {
    liveStore.config.enableNewsGuard = newsGuardEl.checked;
  });
  newsBeforeEl.addEventListener("input", () => {
    liveStore.config.newsBeforeMin = newsBeforeEl.value;
  });
  newsAfterEl.addEventListener("input", () => {
    liveStore.config.newsAfterMin = newsAfterEl.value;
  });
  newsRefreshBtn.addEventListener("click", () => loadNewsBrief(true));
  soundAlertEl.addEventListener("change", () => {
    liveStore.config.soundAlert = soundAlertEl.checked;
  });

  function renderTelegramStatus(info) {
    if (!tgStatusEl) return;
    const configured = !!(info && info.configured);
    tgStatusEl.className = `badge ${configured ? "badge-pass" : "badge-warn"}`;
    tgStatusEl.textContent = configured ? "ĐÃ KẾT NỐI" : "CHƯA CÀI";
    if (info && info.chat_id && tgChatEl && !tgChatEl.value) {
      tgChatEl.value = info.chat_id;
    }
  }

  async function loadTelegramConfig() {
    try {
      const resp = await apiGet("/api/telegram/config");
      liveStore.telegramStatus = resp.config || resp.data || null;
      renderTelegramStatus(liveStore.telegramStatus);
    } catch {
      // ignore on first load
    }
  }

  sendTelegramEl.addEventListener("change", () => {
    liveStore.config.sendTelegram = sendTelegramEl.checked;
  });
  tgSetupBtn.addEventListener("click", () => {
    tgBoxEl.style.display = tgBoxEl.style.display === "none" ? "flex" : "none";
  });
  tgSaveBtn.addEventListener("click", async () => {
    const token = (tgTokenEl.value || "").trim();
    const chatId = (tgChatEl.value || "").trim();
    if (!chatId) {
      ctx.toast("Vui lòng nhập Telegram Chat ID.", "error");
      return;
    }
    try {
      const resp = await apiPost("/api/telegram/config", {
        bot_token: token,
        chat_id: chatId,
        enabled: !!sendTelegramEl.checked,
      });
      liveStore.telegramStatus = resp.config || resp.data || null;
      tgTokenEl.value = "";
      renderTelegramStatus(liveStore.telegramStatus);
      tgBoxEl.style.display = "none";
      ctx.toast("Đã lưu cấu hình Telegram nội bộ.", "success");
    } catch (err) {
      ctx.toast(err.message, "error");
    }
  });
  tgTestBtn.addEventListener("click", async () => {
    try {
      await apiPost("/api/telegram/test", {});
      ctx.toast("Đã gửi tin nhắn thử tới Telegram — kiểm tra điện thoại nhé!", "success");
    } catch (err) {
      ctx.toast(err.message, "error");
      tgBoxEl.style.display = "flex";
    }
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
      liveStore.config.policySource = "__UPLOAD__";
      renderVaultOptions();
      if (liveStore.telegramStatus) {
    renderTelegramStatus(liveStore.telegramStatus);
  }
  loadTelegramConfig();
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

  renderVaultOptions();
  loadVaultPolicies(true);
  if (liveStore.newsBrief) {
    renderNewsBrief(liveStore.newsBrief);
  }
  loadNewsBrief(false);
  if (liveStore.telegramStatus) {
    renderTelegramStatus(liveStore.telegramStatus);
  }
  loadTelegramConfig();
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
