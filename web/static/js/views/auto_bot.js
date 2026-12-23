/**
 * View: Auto-Trading Bot (MT5 Cent / Demo / Paper)
 * On-demand automated trading control panel with 7-layer safety guards,
 * Cent/USD telemetry, live open positions, closed trade log, and audit stream.
 */
import { apiGet, apiPost, escHtml, fmtNum, fmtPct, renderIcons } from "../api.js";

const CENT_CURRENCIES = new Set(["USC", "USX", "EURC", "GBPC", "CENT", "CENTS"]);

function isCentAccount(acct) {
  if (!acct) return true;
  if (typeof acct.is_cent === "boolean") return acct.is_cent;
  const cur = String(acct.currency || "").trim().toUpperCase();
  return CENT_CURRENCIES.has(cur);
}

function fmtAmountWithUsd(val, currency = "USC", isCent = true, usdEquiv = null) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  const cur = String(currency || "USC").toUpperCase();
  const formatted = n.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (isCent || CENT_CURRENCIES.has(cur)) {
    const usd = Number.isFinite(Number(usdEquiv)) ? Number(usdEquiv) : n / 100.0;
    const usdStr = Math.abs(usd).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
    const usdSign = usd < 0 ? "-" : "";
    return `${formatted} ${cur} (~${usdSign}$${usdStr})`;
  }
  return `${formatted} ${cur}`;
}

function fmtSignedAmount(val, currency = "USC", isCent = true, usdVal = null) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  const cur = String(currency || "USC").toUpperCase();
  const sign = n > 0 ? "+" : n < 0 ? "-" : "";
  const formatted = Math.abs(n).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (isCent || CENT_CURRENCIES.has(cur)) {
    const usd = Number.isFinite(Number(usdVal)) ? Number(usdVal) : n / 100.0;
    const uSign = usd > 0 ? "+" : usd < 0 ? "-" : "";
    const uFmt = Math.abs(usd).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
    return `${sign}${formatted} ${cur} (~${uSign}$${uFmt})`;
  }
  return `${sign}${formatted} ${cur}`;
}

function fmtClockShort(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso).slice(0, 19).replace("T", " ");
  const pad = (x) => String(x).padStart(2, "0");
  return `${pad(d.getDate())}/${pad(d.getMonth() + 1)} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function fmtBarTime(iso) {
  if (!iso) return "Chưa có dữ liệu";
  return String(iso).slice(0, 19).replace("T", " ") + " UTC";
}

function modeBadgeClass(mode) {
  const m = String(mode || "PAPER").toUpperCase();
  if (m === "LIVE") return "badge-fail";
  if (m === "DEMO") return "badge-pass";
  return "badge-info";
}

function actionColorClass(action) {
  const a = String(action || "").toUpperCase();
  if (a === "BUY" || a === "HOLD_LONG") return "pos";
  if (a === "SELL" || a === "HOLD_SHORT") return "neg";
  if (a === "EXIT" || a === "EXIT_LONG" || a === "EXIT_SHORT") return "info";
  if (a === "CASH" || a === "NEWS_GUARD") return "warn";
  return "";
}

function logBadgeClass(event, level) {
  const lv = String(level || "").toUpperCase();
  const ev = String(event || "").toUpperCase();
  if (lv === "ERROR" || lv === "CRITICAL" || ev === "KILL_SWITCH" || ev === "ORDER_FAILED" || ev === "POLL_ERROR") {
    return "badge-fail";
  }
  if (lv === "WARN" || ev === "ENTRY_BLOCKED" || ev === "BOT_SOFT_STOP_REQUESTED" || ev === "AUTO_FLATTEN") {
    return "badge-warn";
  }
  if (ev === "ORDER_OPENED" || ev === "BOT_STARTED" || ev === "PAPER_SL_TP_SETTLED" || ev === "POSITION_CLOSED") {
    return "badge-pass";
  }
  return "badge-info";
}

export function updateBotNavPill(status) {
  const pill = document.getElementById("bot-nav-pill");
  if (!pill) return;
  if (status?.stopping_soft) {
    pill.textContent = "SOFT";
    pill.style.background = "rgba(245, 158, 11, 0.22)";
    pill.style.color = "#FBBF24";
    pill.style.borderColor = "rgba(245, 158, 11, 0.55)";
    return;
  }
  if (status?.running) {
    const mode = String(status.mode || "PAPER").toUpperCase();
    pill.textContent = mode;
    if (mode === "LIVE") {
      pill.style.background = "rgba(239, 68, 68, 0.24)";
      pill.style.color = "#FCA5A5";
      pill.style.borderColor = "rgba(239, 68, 68, 0.65)";
    } else if (mode === "DEMO") {
      pill.style.background = "rgba(34, 197, 94, 0.22)";
      pill.style.color = "#4ADE80";
      pill.style.borderColor = "rgba(34, 197, 94, 0.55)";
    } else {
      pill.style.background = "rgba(56, 189, 248, 0.22)";
      pill.style.color = "#38BDF8";
      pill.style.borderColor = "rgba(56, 189, 248, 0.55)";
    }
    return;
  }
  pill.textContent = "OFF";
  pill.style.background = "";
  pill.style.color = "";
  pill.style.borderColor = "";
}

export function mountAutoBot(root, ctx) {
  let mounted = true;
  let refreshTimer = null;
  let refreshInFlight = false;
  let loadedConfig = null;
  let lastStatus = null;
  let vaultPolicies = [];

  root.innerHTML = `
    <div class="lab-grid">
      <section class="panel stack" aria-label="Cấu hình và Điều khiển Auto-Bot">
        <div class="panel-header" style="margin-bottom:4px;">
          <h2 class="panel-title"><i data-lucide="bot"></i> Cấu Hình &amp; Điều Khiển Bot</h2>
          <span class="badge badge-info" id="ab-cfg-mode-badge">PAPER</span>
        </div>

        <div class="field">
          <label for="ab-mode">Chế độ thực thi (Execution Mode)</label>
          <select id="ab-mode" class="input-select">
            <option value="PAPER">PAPER — Mô phỏng 0 rủi ro</option>
            <option value="DEMO">MT5 DEMO — Tài khoản Demo MT5</option>
            <option value="LIVE">MT5 LIVE — Tiền thật (Khóa 2 lớp)</option>
          </select>
        </div>

        <div id="ab-live-lock-box" style="display:none; padding:10px 12px; border-radius:8px; border:1px solid rgba(239,68,68,0.55); background:rgba(239,68,68,0.12);" class="stack">
          <div style="font-size:12px; font-weight:600; color:#FCA5A5;">
            Cảnh báo: Chế độ MT5 LIVE sẽ gửi lệnh trực tiếp bằng TIỀN THẬT.
          </div>
          <label class="checkbox-row" style="margin:0; color:#FECACA;">
            <input id="ab-allow-live" type="checkbox" />
            <span>Tôi xác nhận cho phép Bot đặt lệnh tiền thật trên MT5 Cent</span>
          </label>
        </div>

        <div class="field">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:6px;">
            <label for="ab-policy">Policy Vault (Chiến lược theo Regime)</label>
            <button type="button" id="ab-policy-refresh" class="btn btn-secondary btn-sm" style="padding:2px 7px; font-size:11px;" title="Tải lại danh sách Policy Vault">
              <i data-lucide="refresh-cw" style="width:12px; height:12px;"></i>
            </button>
          </div>
          <select id="ab-policy" class="input-select">
            <option value="">Tự động lấy Policy mới nhất trong Kho</option>
          </select>
        </div>

        <div class="grid-2">
          <div class="field">
            <label for="ab-symbol">MT5 Symbol</label>
            <input id="ab-symbol" type="text" class="input-text" value="XAUUSDc" placeholder="XAUUSDc" />
          </div>
          <div class="field">
            <label for="ab-lot">Fixed Lot</label>
            <input id="ab-lot" type="number" class="input-text" value="0.01" min="0.01" step="0.01" />
          </div>
        </div>

        <div style="font-size:11.5px; line-height:1.45; color:var(--color-muted-foreground); padding:7px 9px; border-radius:6px; background:rgba(56,189,248,0.08); border:1px solid rgba(56,189,248,0.22);">
          Tài khoản Cent (XAUUSDc): 0.01 lot ≈ 1 USC / 1 giá (~16 USC ≈ $0.16 mỗi lệnh SL 0.45%)
        </div>

        <div class="grid-3">
          <div class="field">
            <label for="ab-sl">SL (%)</label>
            <input id="ab-sl" type="number" class="input-text" value="0.45" min="0.05" step="0.05" />
          </div>
          <div class="field">
            <label for="ab-tp">TP (%)</label>
            <input id="ab-tp" type="number" class="input-text" value="1.1" min="0.05" step="0.05" />
          </div>
          <div class="field">
            <label for="ab-poll">Chu kỳ (s)</label>
            <input id="ab-poll" type="number" class="input-text" value="30" min="1" step="5" />
          </div>
        </div>

        <div class="stack" style="gap:7px;">
          <label class="checkbox-row">
            <input id="ab-meta-ml" type="checkbox" checked />
            <span>Bật bộ lọc Meta-Labeling ML</span>
          </label>
          <label class="checkbox-row">
            <input id="ab-news-guard" type="checkbox" checked />
            <span>Bật News Guard khóa sát tin đỏ USD</span>
          </label>
          <label class="checkbox-row">
            <input id="ab-tg" type="checkbox" checked />
            <span>Báo khớp lệnh / chốt lệnh về Telegram</span>
          </label>
          <label class="checkbox-row">
            <input id="ab-no-chase" type="checkbox" checked />
            <span>Không vào đuổi kèo cũ khi mới bấm Bật</span>
          </label>
        </div>

        <div style="border-top:1px solid var(--color-border-subtle); padding-top:10px;" class="stack">
          <div class="label-xs">KHÓA AN TOÀN (SAFETY GUARD)</div>
          <div class="grid-2">
            <div class="field">
              <label for="ab-max-loss">Max Daily Loss (%)</label>
              <input id="ab-max-loss" type="number" class="input-text" value="5" min="0.5" max="100" step="0.5" />
            </div>
            <div class="field">
              <label for="ab-max-trades">Max Daily Trades</label>
              <input id="ab-max-trades" type="number" class="input-text" value="4" min="1" step="1" />
            </div>
          </div>
          <div class="grid-2">
            <div class="field">
              <label for="ab-max-spread">Max Spread (pts · 3 số lẻ)</label>
              <input id="ab-max-spread" type="number" class="input-text" value="450" min="0" step="10" />
            </div>
            <div class="field">
              <label for="ab-magic">Magic Number</label>
              <input id="ab-magic" type="number" class="input-text" value="202612" min="0" step="1" />
            </div>
          </div>
        </div>

        <div style="border-top:1px solid var(--color-border-subtle); padding-top:10px;" class="stack">
          <label class="checkbox-row">
            <input id="ab-use-window" type="checkbox" />
            <span>Giới hạn khung giờ vào lệnh (Giờ VN)</span>
          </label>
          <div id="ab-window-fields" class="stack" style="gap:8px; opacity:0.55;">
            <div class="grid-2">
              <div class="field">
                <label for="ab-win-start">Bắt đầu (VN)</label>
                <input id="ab-win-start" type="time" class="input-text" value="14:00" />
              </div>
              <div class="field">
                <label for="ab-win-end">Kết thúc (VN)</label>
                <input id="ab-win-end" type="time" class="input-text" value="22:30" />
              </div>
            </div>
            <label class="checkbox-row">
              <input id="ab-auto-flatten" type="checkbox" />
              <span>Tự đóng lệnh Bot khi hết khung giờ (tránh ôm qua đêm)</span>
            </label>
          </div>
        </div>

        <div style="border-top:1px solid var(--color-border-subtle); padding-top:10px;" class="stack">
          <button type="button" id="ab-save-btn" class="btn btn-secondary btn-full">
            <i data-lucide="save"></i>
            <span>Lưu Cấu Hình</span>
          </button>

          <div class="grid-2">
            <button type="button" id="ab-start-btn" class="btn btn-primary btn-full">
              <i data-lucide="play"></i>
              <span>Bật Bot</span>
            </button>
            <button type="button" id="ab-once-btn" class="btn btn-secondary btn-full">
              <i data-lucide="step-forward"></i>
              <span>Chạy 1 Nhịp Ngay</span>
            </button>
          </div>

          <div class="grid-2">
            <button type="button" id="ab-soft-stop-btn" class="btn btn-secondary btn-full">
              <i data-lucide="pause-circle"></i>
              <span>Tắt Mềm (Chờ hết lệnh)</span>
            </button>
            <button type="button" id="ab-stop-btn" class="btn btn-danger btn-full">
              <i data-lucide="square"></i>
              <span>Dừng Ngay</span>
            </button>
          </div>

          <button
            type="button"
            id="ab-kill-btn"
            class="btn btn-danger btn-full"
            style="background:rgba(220,38,38,0.88); color:#FFFFFF; border-color:#EF4444; font-weight:700; padding:10px 12px;"
          >
            <i data-lucide="octagon-alert"></i>
            <span>KHẨN CẤP: ĐÓNG HẾT LỆNH &amp; DỪNG (KILL-SWITCH)</span>
          </button>
        </div>
      </section>

      <section class="stack" aria-label="Trạng thái Tài khoản Cent, Vị thế và Nhật ký">
        <div class="panel stack" id="ab-status-panel" style="gap:10px;">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap;">
            <div class="row" style="gap:8px;">
              <span id="ab-run-badge" class="badge badge-warn">ĐÃ TẮT</span>
              <span id="ab-mode-badge" class="badge badge-info">PAPER</span>
              <span id="ab-status-meta" style="font-size:12px; color:var(--color-muted-foreground);">Đang tải trạng thái Auto-Bot...</span>
            </div>
            <div class="row" style="gap:8px;">
              <span class="label-xs" id="ab-sync-clock">AUTO 5s</span>
              <button type="button" id="ab-health-btn" class="btn btn-secondary btn-sm">
                <i data-lucide="activity"></i>
                <span>Kiểm Tra MT5</span>
              </button>
            </div>
          </div>
          <div id="ab-alert-strip" style="display:none; padding:8px 10px; border-radius:6px; font-size:12px;"></div>
          <div id="ab-health-result" style="display:none; padding:9px 11px; border-radius:8px; border:1px solid var(--color-border-subtle); background:rgba(15,23,42,0.65); font-size:12px;"></div>
        </div>

        <div class="kpi-grid" id="ab-kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Số Dư / Equity</div>
            <div class="kpi-value" id="ab-kpi-balance">—</div>
            <div class="kpi-sub" id="ab-kpi-balance-sub">Đang tải...</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Trạng Thái Hôm Nay</div>
            <div class="kpi-value" id="ab-kpi-today">—</div>
            <div class="kpi-sub" id="ab-kpi-today-sub">PnL hôm nay: —</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">MT5 &amp; Spread</div>
            <div class="kpi-value" id="ab-kpi-mt5">—</div>
            <div class="kpi-sub" id="ab-kpi-mt5-sub">Algo Trading: — · Spread: —</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Tín Hiệu Quét Gần Nhất</div>
            <div class="kpi-value" id="ab-kpi-signal">—</div>
            <div class="kpi-sub" id="ab-kpi-signal-sub">Chưa có lượt quét</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="briefcase"></i> Vị Thế Bot Đang Mở</h2>
            <span class="label-xs" id="ab-pos-count">0 VỊ THẾ</span>
          </div>
          <div id="ab-positions-wrap" class="table-wrap">
            <div class="empty-state">Hiện không có vị thế nào đang mở.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="history"></i> Lịch Sử Lệnh Đã Đóng (Paper / Bot)</h2>
            <span class="label-xs" id="ab-trades-count">0 LỆNH</span>
          </div>
          <div id="ab-trades-wrap" class="table-wrap">
            <div class="empty-state">Chưa có lệnh nào được đóng.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title"><i data-lucide="scroll-text"></i> Nhật Ký Thực Thi Real-Time (Audit Log)</h2>
            <span class="label-xs" id="ab-logs-count">MỚI NHẤT Ở TRÊN</span>
          </div>
          <div id="ab-logs-wrap" class="table-wrap" style="max-height:360px; overflow-y:auto;">
            <div class="empty-state">Chưa có bản ghi nhật ký nào.</div>
          </div>
        </div>
      </section>
    </div>
  `;

  // Left-column form elements
  const modeEl = root.querySelector("#ab-mode");
  const cfgModeBadgeEl = root.querySelector("#ab-cfg-mode-badge");
  const liveLockBoxEl = root.querySelector("#ab-live-lock-box");
  const allowLiveEl = root.querySelector("#ab-allow-live");
  const policyEl = root.querySelector("#ab-policy");
  const policyRefreshBtn = root.querySelector("#ab-policy-refresh");
  const symbolEl = root.querySelector("#ab-symbol");
  const lotEl = root.querySelector("#ab-lot");
  const slEl = root.querySelector("#ab-sl");
  const tpEl = root.querySelector("#ab-tp");
  const pollEl = root.querySelector("#ab-poll");
  const metaMlEl = root.querySelector("#ab-meta-ml");
  const newsGuardEl = root.querySelector("#ab-news-guard");
  const tgEl = root.querySelector("#ab-tg");
  const noChaseEl = root.querySelector("#ab-no-chase");
  const maxLossEl = root.querySelector("#ab-max-loss");
  const maxTradesEl = root.querySelector("#ab-max-trades");
  const maxSpreadEl = root.querySelector("#ab-max-spread");
  const magicEl = root.querySelector("#ab-magic");
  const useWindowEl = root.querySelector("#ab-use-window");
  const windowFieldsEl = root.querySelector("#ab-window-fields");
  const winStartEl = root.querySelector("#ab-win-start");
  const winEndEl = root.querySelector("#ab-win-end");
  const autoFlattenEl = root.querySelector("#ab-auto-flatten");

  // Action buttons
  const saveBtn = root.querySelector("#ab-save-btn");
  const startBtn = root.querySelector("#ab-start-btn");
  const onceBtn = root.querySelector("#ab-once-btn");
  const softStopBtn = root.querySelector("#ab-soft-stop-btn");
  const stopBtn = root.querySelector("#ab-stop-btn");
  const killBtn = root.querySelector("#ab-kill-btn");
  const healthBtn = root.querySelector("#ab-health-btn");

  // Right-column telemetry elements
  const runBadgeEl = root.querySelector("#ab-run-badge");
  const modeBadgeEl = root.querySelector("#ab-mode-badge");
  const statusMetaEl = root.querySelector("#ab-status-meta");
  const syncClockEl = root.querySelector("#ab-sync-clock");
  const alertStripEl = root.querySelector("#ab-alert-strip");
  const healthResultEl = root.querySelector("#ab-health-result");

  const kpiBalanceEl = root.querySelector("#ab-kpi-balance");
  const kpiBalanceSubEl = root.querySelector("#ab-kpi-balance-sub");
  const kpiTodayEl = root.querySelector("#ab-kpi-today");
  const kpiTodaySubEl = root.querySelector("#ab-kpi-today-sub");
  const kpiMt5El = root.querySelector("#ab-kpi-mt5");
  const kpiMt5SubEl = root.querySelector("#ab-kpi-mt5-sub");
  const kpiSignalEl = root.querySelector("#ab-kpi-signal");
  const kpiSignalSubEl = root.querySelector("#ab-kpi-signal-sub");

  const posCountEl = root.querySelector("#ab-pos-count");
  const positionsWrapEl = root.querySelector("#ab-positions-wrap");
  const tradesCountEl = root.querySelector("#ab-trades-count");
  const tradesWrapEl = root.querySelector("#ab-trades-wrap");
  const logsCountEl = root.querySelector("#ab-logs-count");
  const logsWrapEl = root.querySelector("#ab-logs-wrap");

  function syncModeUi() {
    const mode = String(modeEl.value || "PAPER").toUpperCase();
    liveLockBoxEl.style.display = mode === "LIVE" ? "" : "none";
    cfgModeBadgeEl.textContent = mode;
    cfgModeBadgeEl.className = `badge ${modeBadgeClass(mode)}`;
  }

  function syncWindowUi() {
    const enabled = !!useWindowEl.checked;
    windowFieldsEl.style.opacity = enabled ? "1" : "0.55";
    winStartEl.disabled = !enabled;
    winEndEl.disabled = !enabled;
    autoFlattenEl.disabled = !enabled;
  }

  function renderPolicyOptions(selectedId = null) {
    const currentVal = selectedId !== null ? String(selectedId || "") : String(policyEl.value || "");
    const opts = [{ value: "", label: "Tự động lấy Policy mới nhất trong Kho" }];
    for (const p of vaultPolicies) {
      const oos = p.oos_summary || {};
      const ret = Number(oos.total_return_pct || 0);
      const pf = Number(oos.profit_factor || 0);
      opts.push({
        value: String(p.policy_id || ""),
        label: `${p.name || p.policy_id} (OOS ${fmtPct(ret)} · PF ${fmtNum(pf, 2)})`,
      });
    }
    if (currentVal && !opts.some((o) => o.value === currentVal)) {
      opts.push({ value: currentVal, label: `${currentVal} (đã cấu hình)` });
    }
    policyEl.innerHTML = opts
      .map(
        (o) =>
          `<option value="${escHtml(o.value)}" ${o.value === currentVal ? "selected" : ""}>${escHtml(o.label)}</option>`
      )
      .join("");
  }

  function applyConfigToForm(cfg) {
    if (!cfg) return;
    loadedConfig = cfg;
    const safety = cfg.safety || {};

    modeEl.value = String(cfg.mode || "PAPER").toUpperCase();
    allowLiveEl.checked = !!safety.allow_live_real_money;
    renderPolicyOptions(cfg.policy_id || "");
    symbolEl.value = cfg.mt5_symbol || "XAUUSDc";
    lotEl.value = String(safety.fixed_lot ?? 0.01);
    slEl.value = String(Number(((Number(cfg.sl_pct ?? 0.0045)) * 100).toFixed(4)));
    tpEl.value = String(Number(((Number(cfg.tp_pct ?? 0.011)) * 100).toFixed(4)));
    pollEl.value = String(cfg.poll_interval_sec ?? 30);

    metaMlEl.checked = cfg.enable_meta_labeling !== false;
    newsGuardEl.checked = cfg.enable_news_guard !== false;
    tgEl.checked = cfg.notify_telegram !== false;
    noChaseEl.checked = safety.no_chase_on_start !== false;

    maxLossEl.value = String(safety.max_daily_loss_pct ?? 5);
    maxTradesEl.value = String(safety.max_daily_trades ?? 4);
    maxSpreadEl.value = String(safety.max_spread_points ?? 50);
    magicEl.value = String(safety.magic_number ?? 202612);

    useWindowEl.checked = !!safety.use_trading_window;
    winStartEl.value = safety.window_start_vn || "14:00";
    winEndEl.value = safety.window_end_vn || "22:30";
    autoFlattenEl.checked = !!safety.auto_flatten_at_end;

    syncModeUi();
    syncWindowUi();
  }

  function collectFormPayload() {
    const mode = String(modeEl.value || "PAPER").toUpperCase();
    const slPctVal = parseFloat(slEl.value);
    const tpPctVal = parseFloat(tpEl.value);
    const payload = {
      mode,
      dataset_id: loadedConfig?.dataset_id || "sqlite:XAUUSD_M15",
      mt5_symbol: String(symbolEl.value || "XAUUSDc").trim() || "XAUUSDc",
      policy_id: String(policyEl.value || "").trim(),
      sl_pct: Number.isFinite(slPctVal) && slPctVal > 0 ? slPctVal / 100.0 : 0.0045,
      tp_pct: Number.isFinite(tpPctVal) && tpPctVal > 0 ? tpPctVal / 100.0 : 0.011,
      poll_interval_sec: Math.max(1, parseInt(pollEl.value, 10) || 30),
      enable_meta_labeling: !!metaMlEl.checked,
      enable_news_guard: !!newsGuardEl.checked,
      notify_telegram: !!tgEl.checked,
      safety: {
        fixed_lot: parseFloat(lotEl.value) || 0.01,
        max_daily_loss_pct: parseFloat(maxLossEl.value) || 5.0,
        max_daily_trades: parseInt(maxTradesEl.value, 10) || 4,
        max_spread_points: parseFloat(maxSpreadEl.value),
        magic_number: parseInt(magicEl.value, 10) || 202612,
        allow_live_real_money: mode === "LIVE" ? !!allowLiveEl.checked : false,
        no_chase_on_start: !!noChaseEl.checked,
        use_trading_window: !!useWindowEl.checked,
        window_start_vn: String(winStartEl.value || "14:00").trim() || "14:00",
        window_end_vn: String(winEndEl.value || "22:30").trim() || "22:30",
        auto_flatten_at_end: !!autoFlattenEl.checked,
      },
    };
    if (!Number.isFinite(payload.safety.max_spread_points)) {
      payload.safety.max_spread_points = 50.0;
    }
    return payload;
  }

  function syncControlButtons(status) {
    const running = !!status?.running;
    const soft = !!status?.stopping_soft;
    startBtn.disabled = running;
    softStopBtn.disabled = !running || soft;
    stopBtn.disabled = !running;
    modeEl.disabled = running;
    modeEl.title = running ? "Hãy dừng Bot trước khi đổi chế độ PAPER / DEMO / LIVE" : "";
  }

  function renderStatus(status) {
    if (!mounted || !status) return;
    lastStatus = status;
    updateBotNavPill(status);
    syncControlButtons(status);

    const cfg = status.config || {};
    const safety = cfg.safety || {};
    const acct = status.account || {};
    const daily = status.daily_state || {};
    const lastSig = status.last_signal || null;
    const lastDec = status.last_decision || null;
    const positions = status.open_positions || [];
    const mode = String(status.mode || cfg.mode || "PAPER").toUpperCase();

    // Top status banner
    if (status.stopping_soft) {
      runBadgeEl.className = "badge badge-warn";
      runBadgeEl.textContent = "ĐANG TẮT MỀM (CHỜ ĐÓNG LỆNH)";
    } else if (status.running) {
      runBadgeEl.className = "badge badge-pass";
      runBadgeEl.textContent = "ĐANG CHẠY";
    } else if (status.kill_switch_active) {
      runBadgeEl.className = "badge badge-fail";
      runBadgeEl.textContent = "ĐÃ KHÓA (KILL-SWITCH)";
    } else if (daily.halted_reason) {
      runBadgeEl.className = "badge badge-fail";
      runBadgeEl.textContent = "ĐÃ DỪNG (HALTED)";
    } else {
      runBadgeEl.className = "badge badge-warn";
      runBadgeEl.textContent = "ĐÃ TẮT";
    }

    modeBadgeEl.className = `badge ${modeBadgeClass(mode)}`;
    modeBadgeEl.textContent = mode;

    const metaParts = [
      `Data: ${cfg.dataset_id || "sqlite:XAUUSD_M15"}`,
      `Ticks: ${status.tick_count ?? 0}`,
    ];
    if (status.started_at && status.running) {
      metaParts.push(`Bật lúc: ${fmtClockShort(status.started_at)}`);
    }
    if (status.last_tick_at) {
      metaParts.push(`Nhịp cuối: ${fmtClockShort(status.last_tick_at)}`);
    }
    statusMetaEl.textContent = metaParts.join(" · ");

    // Alert strip (kill-switch / halted / last_error / account error)
    const alerts = [];
    if (status.kill_switch_active) {
      alerts.push(`Kill-Switch đang kích hoạt (${daily.halted_reason || "MANUAL_KILL_SWITCH"}). Bấm "Bật Bot" để mở khóa lại khi đã an toàn.`);
    } else if (daily.halted_reason) {
      alerts.push(`Khóa an toàn trong ngày: ${daily.halted_reason}`);
    }
    if (status.last_error) {
      alerts.push(`Lỗi gần nhất: ${status.last_error}`);
    }
    if (acct.ok === false && acct.error) {
      alerts.push(`Trạng thái kết nối Broker: ${acct.error}`);
    }
    if (alerts.length) {
      alertStripEl.style.display = "";
      alertStripEl.style.background = "rgba(239, 68, 68, 0.12)";
      alertStripEl.style.border = "1px solid rgba(239, 68, 68, 0.45)";
      alertStripEl.style.color = "#FCA5A5";
      alertStripEl.textContent = alerts.join(" | ");
    } else {
      alertStripEl.style.display = "none";
    }

    // KPI 1: Balance / Equity
    const cent = isCentAccount(acct);
    const currency = acct.currency || cfg.paper_currency || "USC";
    if (acct.ok !== false && Number.isFinite(Number(acct.balance))) {
      kpiBalanceEl.style.fontSize = "15px";
      kpiBalanceEl.textContent = fmtAmountWithUsd(acct.balance, currency, cent, acct.balance_usd_equiv);
      const eqText = fmtAmountWithUsd(acct.equity ?? acct.balance, currency, cent, acct.equity_usd_equiv);
      const flt = Number(acct.floating_pnl || 0);
      const fltCls = flt > 0 ? "pos" : flt < 0 ? "neg" : "";
      kpiBalanceSubEl.innerHTML = `Equity: <span class="mono">${escHtml(eqText)}</span> · Nổi: <span class="mono ${fltCls}">${escHtml(fmtSignedAmount(flt, currency, cent))}</span>`;
    } else {
      kpiBalanceEl.style.fontSize = "18px";
      kpiBalanceEl.textContent = "N/A";
      kpiBalanceSubEl.textContent = acct.error || "Chưa kết nối tài khoản";
    }

    // KPI 2: Today status
    const tradesToday = Number(daily.trades_today || 0);
    const maxDailyTrades = Number(safety.max_daily_trades || 4);
    const pnlToday = Number(daily.realized_pnl_today || 0);
    kpiTodayEl.textContent = `${tradesToday} / ${maxDailyTrades} lệnh`;
    kpiTodayEl.className = `kpi-value ${tradesToday >= maxDailyTrades ? "warn" : ""}`;
    const pnlCls = pnlToday > 0 ? "pos" : pnlToday < 0 ? "neg" : "";
    kpiTodaySubEl.innerHTML = `PnL hôm nay: <span class="mono ${pnlCls}">${escHtml(fmtSignedAmount(pnlToday, currency, cent))}</span>`;

    // KPI 3: MT5 & Spread
    const acctMode = String(acct.account_trade_mode || (mode === "PAPER" ? "PAPER" : "OFFLINE")).toUpperCase();
    kpiMt5El.textContent = acctMode;
    kpiMt5El.className = `kpi-value ${acctMode === "REAL" ? "neg" : acctMode === "DEMO" ? "pos" : "info"}`;
    const algoOn = acct.trade_allowed === true;
    const spreadPts = Number.isFinite(Number(acct.spread_points)) ? `${fmtNum(acct.spread_points, 1)} pts` : "—";
    const symRes = acct.symbol_resolved || cfg.mt5_symbol || "XAUUSDc";
    kpiMt5SubEl.innerHTML = `Algo: <strong class="${algoOn ? "pos" : "neg"}">${algoOn ? "ON" : "OFF"}</strong> · Spread: <span class="mono">${escHtml(spreadPts)}</span> (${escHtml(symRes)})`;

    // KPI 4: Latest scanned signal
    if (lastSig && lastSig.action) {
      const act = String(lastSig.action).toUpperCase();
      kpiSignalEl.textContent = act;
      kpiSignalEl.className = `kpi-value ${actionColorClass(act)}`;
      const decTxt = lastDec && !lastDec.allowed ? ` · Chặn: ${lastDec.code}` : lastSig.regime ? ` · ${lastSig.regime}` : "";
      kpiSignalSubEl.textContent = `${fmtBarTime(lastSig.bar_time)}${decTxt}`;
    } else {
      kpiSignalEl.textContent = "—";
      kpiSignalEl.className = "kpi-value";
      kpiSignalSubEl.textContent = "Chưa có tín hiệu quét";
    }

    // Open Positions Table
    posCountEl.textContent = `${positions.length} VỊ THẾ`;
    if (!positions.length) {
      positionsWrapEl.innerHTML = `<div class="empty-state">Hiện không có vị thế Bot nào đang mở (Magic #${escHtml(safety.magic_number ?? 202612)}).</div>`;
    } else {
      positionsWrapEl.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Ticket</th>
              <th>Chiều</th>
              <th>Lot</th>
              <th>Entry</th>
              <th>SL</th>
              <th>TP</th>
              <th>PnL Tạm</th>
            </tr>
          </thead>
          <tbody>
            ${positions
              .map((p) => {
                const side = String(p.side || "").toUpperCase();
                const isLong = side === "LONG" || side === "BUY";
                const prof = Number(p.profit || 0);
                const profCls = prof > 0 ? "pos" : prof < 0 ? "neg" : "";
                const pCur = p.currency || currency;
                const pCent = CENT_CURRENCIES.has(String(pCur).toUpperCase()) || cent;
                return `
                  <tr>
                    <td class="mono">#${escHtml(p.ticket)}</td>
                    <td><span class="badge ${isLong ? "badge-pass" : "badge-fail"}">${escHtml(side)}</span></td>
                    <td class="num">${fmtNum(p.volume, 2)}</td>
                    <td class="num">${fmtNum(p.entry_price, 2)}</td>
                    <td class="num">${p.sl ? fmtNum(p.sl, 2) : "—"}</td>
                    <td class="num">${p.tp ? fmtNum(p.tp, 2) : "—"}</td>
                    <td class="num ${profCls}">${escHtml(fmtSignedAmount(prof, pCur, pCent, p.profit_usd))}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      `;
    }
  }

  function renderTrades(trades) {
    if (!mounted) return;
    const rows = Array.isArray(trades) ? trades : [];
    tradesCountEl.textContent = `${rows.length} LỆNH`;
    if (!rows.length) {
      tradesWrapEl.innerHTML = `<div class="empty-state">Chưa có lệnh nào đã đóng trong nhật ký Paper / Bot.</div>`;
      return;
    }
    tradesWrapEl.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Ticket</th>
            <th>Chiều</th>
            <th>Lot</th>
            <th>Vào → Đóng</th>
            <th>PnL (USC / USD)</th>
            <th>Lý Do Đóng</th>
            <th>Thời Gian</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((t) => {
              const side = String(t.side || "").toUpperCase();
              const isLong = side === "LONG" || side === "BUY";
              const pnl = Number(t.pnl || 0);
              const pnlCls = pnl > 0 ? "pos" : pnl < 0 ? "neg" : "";
              const cur = t.currency || "USC";
              const cent = CENT_CURRENCIES.has(String(cur).toUpperCase());
              const reason = String(t.reason || "EXIT");
              const reasonCls = reason.includes("TP")
                ? "badge-pass"
                : reason.includes("SL") || reason.includes("KILL")
                  ? "badge-fail"
                  : "badge-info";
              return `
                <tr>
                  <td class="mono">#${escHtml(t.ticket)}</td>
                  <td><span class="badge ${isLong ? "badge-pass" : "badge-fail"}">${escHtml(side)}</span></td>
                  <td class="num">${fmtNum(t.volume, 2)}</td>
                  <td class="num">${fmtNum(t.entry_price, 2)} → ${fmtNum(t.exit_price, 2)}</td>
                  <td class="num ${pnlCls}">${escHtml(fmtSignedAmount(pnl, cur, cent, t.pnl_usd))}</td>
                  <td><span class="badge ${reasonCls}">${escHtml(reason)}</span></td>
                  <td class="mono" style="font-size:11.5px;">${escHtml(fmtClockShort(t.closed_at))}</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;
  }

  function renderLogs(logs) {
    if (!mounted) return;
    const rows = Array.isArray(logs) ? logs : [];
    logsCountEl.textContent = `${rows.length} BẢN GHI`;
    if (!rows.length) {
      logsWrapEl.innerHTML = `<div class="empty-state">Chưa có bản ghi Audit Log nào.</div>`;
      return;
    }
    logsWrapEl.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Thời Gian</th>
            <th>Sự Kiện</th>
            <th>Mã / Hành Động</th>
            <th>Chi Tiết</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((log) => {
              const ev = String(log.event || "INFO");
              const lv = String(log.level || "INFO");
              const det = log.details || {};
              const code = det.decision?.code || det.reason || det.action || lv;
              return `
                <tr>
                  <td class="mono" style="white-space:nowrap; font-size:11.5px;">${escHtml(fmtClockShort(log.timestamp_utc))}</td>
                  <td><span class="badge ${logBadgeClass(ev, lv)}">${escHtml(ev)}</span></td>
                  <td class="mono" style="font-size:11.5px;">${escHtml(String(code))}</td>
                  <td style="font-size:12px;">${escHtml(log.message || "")}</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;
  }

  async function loadPolicies(silent = true) {
    try {
      const resp = await apiGet("/api/policies");
      if (!mounted) return;
      vaultPolicies = resp.policies || [];
      renderPolicyOptions(loadedConfig?.policy_id ?? policyEl.value);
      if (!silent) ctx.toast(`Đã tải ${vaultPolicies.length} Policy từ Kho.`, "info");
    } catch (err) {
      if (!silent && mounted) ctx.toast(`Không tải được Policy Vault: ${err.message}`, "error");
    }
  }

  async function refreshTelemetry(silent = true) {
    if (!mounted || refreshInFlight) return;
    refreshInFlight = true;
    try {
      const [stResp, logResp, trResp] = await Promise.all([
        apiGet("/api/bot/status"),
        apiGet("/api/bot/logs?limit=60"),
        apiGet("/api/bot/trades?limit=50"),
      ]);
      if (!mounted) return;
      if (stResp?.data) {
        renderStatus(stResp.data);
      }
      renderLogs(logResp?.logs || []);
      renderTrades(trResp?.trades || []);
      syncClockEl.textContent = `CẬP NHẬT ${new Date().toLocaleTimeString("vi-VN", { hour12: false })}`;
    } catch (err) {
      if (!silent && mounted) {
        ctx.toast(`Lỗi cập nhật trạng thái Bot: ${err.message}`, "error");
      }
    } finally {
      refreshInFlight = false;
    }
  }

  async function initialLoad() {
    try {
      const [cfgResp] = await Promise.all([apiGet("/api/bot/config"), loadPolicies(true)]);
      if (!mounted) return;
      if (cfgResp?.config) {
        applyConfigToForm(cfgResp.config);
      }
      await refreshTelemetry(true);
    } catch (err) {
      if (mounted) ctx.toast(`Lỗi nạp cấu hình Auto-Bot: ${err.message}`, "error");
    }
  }

  async function saveConfig({ silent = false } = {}) {
    const payload = collectFormPayload();
    const resp = await apiPost("/api/bot/config", payload);
    if (!mounted) return null;
    if (resp?.config) {
      applyConfigToForm(resp.config);
    }
    if (!silent) {
      ctx.toast(`Đã lưu cấu hình Bot (${resp.config?.mode || payload.mode} · ${resp.config?.mt5_symbol || payload.mt5_symbol}).`, "success");
    }
    await refreshTelemetry(true);
    return resp.config;
  }

  async function runOnce() {
    onceBtn.disabled = true;
    ctx.setBusy(true, "Bot đang chạy 1 nhịp quét...");
    try {
      const resp = await apiPost("/api/bot/run-once", {});
      if (!mounted) return;
      const d = resp.data || {};
      ctx.toast(`Nhịp quét xong: Tín hiệu ${d.signal_action || "WAIT"} → ${d.action_taken || "NOOP"}`, "info");
      await refreshTelemetry(true);
    } catch (err) {
      if (mounted) ctx.toast(`Lỗi chạy 1 nhịp: ${err.message}`, "error");
    } finally {
      if (mounted) onceBtn.disabled = false;
      ctx.setBusy(false);
    }
  }

  // Event listeners
  modeEl.addEventListener("change", syncModeUi);
  useWindowEl.addEventListener("change", syncWindowUi);
  policyRefreshBtn.addEventListener("click", () => loadPolicies(false));

  saveBtn.addEventListener("click", async () => {
    saveBtn.disabled = true;
    try {
      await saveConfig({ silent: false });
    } catch (err) {
      if (mounted) ctx.toast(`Không lưu được cấu hình: ${err.message}`, "error");
    } finally {
      if (mounted) saveBtn.disabled = false;
    }
  });

  startBtn.addEventListener("click", async () => {
    startBtn.disabled = true;
    ctx.setBusy(true, "Đang khởi động Auto-Bot...");
    try {
      if (!lastStatus?.running) {
        await saveConfig({ silent: true });
      }
      const resp = await apiPost("/api/bot/start", {});
      if (!mounted) return;
      const st = resp.data?.status;
      if (st) renderStatus(st);
      ctx.toast(`Đã BẬT Auto-Bot (${st?.mode || modeEl.value}) thành công.`, "success");
      await refreshTelemetry(true);
    } catch (err) {
      if (mounted) ctx.toast(`Không thể bật Bot: ${err.message}`, "error");
      await refreshTelemetry(true);
    } finally {
      ctx.setBusy(false);
      if (mounted) syncControlButtons(lastStatus);
    }
  });

  onceBtn.addEventListener("click", runOnce);

  softStopBtn.addEventListener("click", async () => {
    softStopBtn.disabled = true;
    try {
      const resp = await apiPost("/api/bot/stop", { soft: true });
      if (!mounted) return;
      const d = resp.data || {};
      if (d.status) renderStatus(d.status);
      ctx.toast(
        d.stopping_soft
          ? `Đã bật Tắt Mềm: chờ ${d.open_positions || 1} lệnh đang mở đóng xong sẽ tự dừng.`
          : "Không có lệnh đang mở — Bot đã dừng hẳn.",
        "info"
      );
      await refreshTelemetry(true);
    } catch (err) {
      if (mounted) ctx.toast(`Lỗi Tắt Mềm: ${err.message}`, "error");
    } finally {
      if (mounted) syncControlButtons(lastStatus);
    }
  });

  stopBtn.addEventListener("click", async () => {
    stopBtn.disabled = true;
    try {
      const resp = await apiPost("/api/bot/stop", { soft: false });
      if (!mounted) return;
      if (resp.data?.status) renderStatus(resp.data.status);
      ctx.toast("Đã dừng Auto-Bot ngay lập tức.", "info");
      await refreshTelemetry(true);
    } catch (err) {
      if (mounted) ctx.toast(`Lỗi dừng Bot: ${err.message}`, "error");
    } finally {
      if (mounted) syncControlButtons(lastStatus);
    }
  });

  killBtn.addEventListener("click", async () => {
    const confirmed = window.confirm(
      "XÁC NHẬN KHẨN CẤP (KILL-SWITCH):\n\nBot sẽ LẬP TỨC đóng toàn bộ vị thế đang mở thuộc Magic Number của Bot và khóa dừng toàn bộ vòng quét.\nBạn có chắc chắn muốn thực hiện?"
    );
    if (!confirmed) return;

    killBtn.disabled = true;
    ctx.setBusy(true, "Đang kích hoạt KILL-SWITCH...");
    try {
      const resp = await apiPost("/api/bot/kill-switch", { reason: "MANUAL_KILL_SWITCH" });
      if (!mounted) return;
      const d = resp.data || {};
      if (d.status) renderStatus(d.status);
      const closedCount = (d.closed_positions || []).length;
      ctx.toast(`KILL-SWITCH hoàn tất: Đã đóng ${closedCount} vị thế và dừng Bot.`, "error");
      await refreshTelemetry(true);
    } catch (err) {
      if (mounted) ctx.toast(`Lỗi Kill-Switch: ${err.message}`, "error");
    } finally {
      if (mounted) killBtn.disabled = false;
      ctx.setBusy(false);
    }
  });

  healthBtn.addEventListener("click", async () => {
    healthBtn.disabled = true;
    healthResultEl.style.display = "";
    healthResultEl.innerHTML = `<span style="color:var(--color-muted-foreground);">Đang kiểm tra kết nối MetaTrader 5 Terminal...</span>`;
    try {
      const resp = await apiGet("/api/bot/health");
      if (!mounted) return;
      const h = resp.data || {};
      const ok = !!h.ok;
      const cent = isCentAccount(h);
      const cur = h.currency || "USC";
      if (ok) {
        healthResultEl.innerHTML = `
          <div class="row" style="gap:8px; margin-bottom:4px;">
            <span class="badge badge-pass">MT5 KẾT NỐI OK</span>
            <span class="badge ${modeBadgeClass(h.account_trade_mode === "REAL" ? "LIVE" : h.account_trade_mode)}">${escHtml(h.account_trade_mode || "UNKNOWN")}</span>
            <span class="badge ${h.trade_allowed ? "badge-pass" : "badge-fail"}">Algo Trading: ${h.trade_allowed ? "ON" : "OFF"}</span>
            <span class="mono" style="font-size:11.5px;">Worker: ${escHtml(h.execution_mode || "—")}</span>
          </div>
          <div style="color:var(--color-muted-foreground);">
            Login <strong class="mono">${escHtml(h.account_login ?? "—")}</strong> (${escHtml(h.account_server || "—")}) ·
            Symbol: <strong class="mono">${escHtml(h.symbol_resolved || "—")}</strong> ·
            Spread: <strong class="mono">${fmtNum(h.spread_points, 1)} pts</strong> ·
            Balance: <strong class="mono">${escHtml(fmtAmountWithUsd(h.balance, cur, cent, h.balance_usd_equiv))}</strong>
          </div>
        `;
        ctx.toast(`MT5 OK (${h.account_trade_mode || "MT5"} · ${h.symbol_resolved || ""})`, "success");
      } else {
        healthResultEl.innerHTML = `
          <div class="row" style="gap:8px; margin-bottom:4px;">
            <span class="badge badge-fail">CHƯA KẾT NỐI MT5</span>
            <span class="mono" style="font-size:11.5px;">Worker: ${escHtml(h.execution_mode || "unavailable")}</span>
          </div>
          <div class="neg">${escHtml(h.error || "Không thể kết nối MetaTrader 5 Terminal.")}</div>
        `;
        ctx.toast(h.error || "Chưa kết nối được MT5 Terminal.", "error");
      }
    } catch (err) {
      if (mounted) {
        healthResultEl.innerHTML = `<span class="neg">Lỗi kiểm tra MT5: ${escHtml(err.message)}</span>`;
        ctx.toast(`Lỗi kiểm tra MT5: ${err.message}`, "error");
      }
    } finally {
      if (mounted) healthBtn.disabled = false;
    }
  });

  ctx.setRunShortcut(() => runOnce());
  syncModeUi();
  syncWindowUi();
  renderIcons();

  initialLoad();
  refreshTimer = setInterval(() => {
    refreshTelemetry(true);
  }, 5000);

  return () => {
    mounted = false;
    if (refreshTimer) {
      clearInterval(refreshTimer);
      refreshTimer = null;
    }
    ctx.setRunShortcut(null);
  };
}
