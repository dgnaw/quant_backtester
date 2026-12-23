/**
 * QuantBacktester Pro — Main SPA Controller & Router
 */
import { apiGet, apiPost, apiUploadCsv, escHtml, renderIcons } from "./api.js";
import { mountAutoBot, updateBotNavPill } from "./views/auto_bot.js";
import { mountBacktestLab } from "./views/backtest_lab.js";
import { mountHistory } from "./views/history.js";
import { mountLiveSignal } from "./views/live_signal.js";
import { mountRegimeBot } from "./views/regime_bot.js";
import { mountStrategyCatalog } from "./views/strategy_catalog.js";
import { mountWalkForward } from "./views/walk_forward.js";

const ROUTES = {
  lab: {
    title: "Single Backtest Lab",
    subtitle: "Kiểm thử chiến lược đơn lẻ với kiểm toán chống nhìn trước (Anti-Lookahead)",
    mount: mountBacktestLab,
  },
  regime: {
    title: "Regime Intelligence & Auto-Bot",
    subtitle: "Nhận diện chế độ thị trường nhân quả + Huấn luyện chọn chiến lược tự động + Cổng CASH",
    mount: mountRegimeBot,
  },
  "walk-forward": {
    title: "Walk-Forward Out-of-Sample",
    subtitle: "Huấn luyện lại độc lập theo từng fold và so sánh mù với các chiến lược đơn lẻ",
    mount: mountWalkForward,
  },
  "live-signal": {
    title: "Live Signal Monitor (Đánh Tay)",
    subtitle: "Quét cây nến đóng gần nhất để báo kèo BUY / SELL / CASH kèm mức Entry, SL, TP tham khảo",
    mount: mountLiveSignal,
  },
  "auto-bot": {
    title: "Auto-Trading Bot (MT5 Cent)",
    subtitle: "Tự động vào/đóng lệnh theo PolicyMap + Meta-ML + 7 Lớp Khóa An Toàn (Bật/Tắt chủ động)",
    mount: mountAutoBot,
  },
  strategies: {
    title: "Thư Viện 15 Chiến Lược Built-In",
    subtitle: "7 phong cách giao dịch: Trend, Range, Momentum, Breakout, Pullback, Gap & Scalping",
    mount: mountStrategyCatalog,
  },
  history: {
    title: "Lịch Sử Chạy & Xuất Dữ Liệu",
    subtitle: "Đối chiếu kết quả các lần mô phỏng trong phiên và tải báo cáo JSON",
    mount: mountHistory,
  },
};

const state = {
  route: "lab",
  datasets: [],
  datasetId: "synthetic_multi_regime_360",
  strategies: [],
  selectedStrategy: "ema_trend",
  lastBacktest: null,
  lastRegime: null,
  lastWalkForward: null,
  lastLiveSignal: null,
  uploadedPolicyMap: null,
  uploadedPolicyName: "",
};

let cleanupView = () => {};
let activeRunShortcut = null;

const mainEl = document.getElementById("main-content");
const pageTitleEl = document.getElementById("page-title");
const pageSubtitleEl = document.getElementById("page-subtitle");
const statusChipEl = document.getElementById("engine-status-chip");
const statusTextEl = document.getElementById("engine-status-text");
const datasetSelectEl = document.getElementById("global-dataset-select");
const datasetMetaEl = document.getElementById("global-dataset-meta");
const csvInputEl = document.getElementById("csv-upload-input");
const historyBadgeEl = document.getElementById("history-badge");
const toastRegionEl = document.getElementById("toast-region");
const sidebarEl = document.getElementById("sidebar");
const backdropEl = document.getElementById("sidebar-backdrop");

function toast(message, kind = "info") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  toastRegionEl.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 4200);
}

function setBusy(busy, label = "Engine Sẵn Sàng") {
  statusChipEl.classList.toggle("busy", !!busy);
  statusTextEl.textContent = busy ? label : "Engine Sẵn Sàng";
}

function closeSidebarMobile() {
  sidebarEl.classList.remove("open");
  backdropEl.classList.remove("open");
}

function renderDatasetDropdown() {
  datasetSelectEl.innerHTML = state.datasets
    .map(
      (d) =>
        `<option value="${escHtml(d.dataset_id)}" ${d.dataset_id === state.datasetId ? "selected" : ""}>${escHtml(
          d.label
        )}</option>`
    )
    .join("");
  const current = state.datasets.find((d) => d.dataset_id === state.datasetId);
  datasetMetaEl.textContent = current
    ? `${current.bars > 0 ? `${current.bars} nến · ` : ""}${current.description}`
    : "";
}

async function refreshHistoryCount() {
  try {
    const resp = await apiGet("/api/history");
    historyBadgeEl.textContent = String((resp.history || []).length);
  } catch (_) {}
}

function navigate(routeKey) {
  const key = ROUTES[routeKey] ? routeKey : "lab";
  state.route = key;
  if (window.location.hash !== `#/${key}`) {
    window.history.replaceState(null, "", `#/${key}`);
  }

  for (const btn of document.querySelectorAll(".nav-item[data-route]")) {
    btn.classList.toggle("active", btn.dataset.route === key);
  }

  const def = ROUTES[key];
  pageTitleEl.textContent = def.title;
  pageSubtitleEl.textContent = def.subtitle;

  try {
    cleanupView();
  } catch (_) {}
  mainEl.innerHTML = "";
  cleanupView =
    def.mount(mainEl, {
      state,
      toast,
      setBusy,
      navigate,
      refreshHistoryCount,
      setRunShortcut: (fn) => {
        activeRunShortcut = fn;
      },
    }) || (() => {});

  closeSidebarMobile();
  renderIcons();
}

async function bootstrap() {
  setBusy(true, "Đang nạp dữ liệu...");
  try {
    const [dsResp, stratResp] = await Promise.all([apiGet("/api/datasets"), apiGet("/api/strategies")]);
    state.datasets = dsResp.datasets || [];
    state.strategies = stratResp.strategies || [];
    if (state.datasets.length && !state.datasets.some((d) => d.dataset_id === state.datasetId)) {
      state.datasetId = state.datasets[0].dataset_id;
    }
    renderDatasetDropdown();
    await refreshHistoryCount();
    apiGet("/api/bot/status")
      .then((resp) => {
        if (resp?.data) updateBotNavPill(resp.data);
      })
      .catch(() => {});
  } catch (err) {
    toast(`Lỗi khởi tạo: ${err.message}`, "error");
  } finally {
    setBusy(false);
  }

  const initialHash = window.location.hash.replace(/^#\/?/, "");
  navigate(ROUTES[initialHash] ? initialHash : "lab");
}

// Event bindings
document.querySelectorAll(".nav-item[data-route]").forEach((btn) => {
  btn.addEventListener("click", () => navigate(btn.dataset.route));
});

datasetSelectEl.addEventListener("change", () => {
  state.datasetId = datasetSelectEl.value;
  renderDatasetDropdown();
  toast(`Đã chuyển nguồn dữ liệu sang '${state.datasetId}'`, "info");
});

csvInputEl.addEventListener("change", async () => {
  const file = csvInputEl.files?.[0];
  if (!file) return;
  setBusy(true, "Đang tải lên CSV...");
  try {
    const meta = await apiUploadCsv(file);
    state.datasets.push(meta);
    state.datasetId = meta.dataset_id;
    renderDatasetDropdown();
    toast(`Đã tải lên '${file.name}' (${meta.bars} nến)`, "success");
  } catch (err) {
    toast(`Lỗi upload CSV: ${err.message}`, "error");
  } finally {
    csvInputEl.value = "";
    setBusy(false);
  }
});

document.getElementById("open-sidebar-btn")?.addEventListener("click", () => {
  sidebarEl.classList.add("open");
  backdropEl.classList.add("open");
});
document.getElementById("close-sidebar-btn")?.addEventListener("click", closeSidebarMobile);
backdropEl.addEventListener("click", closeSidebarMobile);

window.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && typeof activeRunShortcut === "function") {
    e.preventDefault();
    activeRunShortcut();
  }
});

window.addEventListener("hashchange", () => {
  const key = window.location.hash.replace(/^#\/?/, "");
  if (ROUTES[key] && key !== state.route) {
    navigate(key);
  }
});

// MT5 Update Modal Logic
const mt5Modal = document.getElementById("mt5-modal");
const mt5Banner = document.getElementById("mt5-status-banner");
const mt5MissingLabel = document.getElementById("mt5-missing-label");
const mt5IncludeMissing = document.getElementById("mt5-include-missing");
const mt5CustomInput = document.getElementById("mt5-custom-tables");
const mt5ResultsWrap = document.getElementById("mt5-results-wrap");
const mt5RunBtn = document.getElementById("run-mt5-update-btn");

function renderMt5Status(st) {
  if (!st) return;
  const existCount = (st.existing_tables || []).length;
  const missList = st.missing_recommended_tables || [];
  const shortList = st.short_tables || [];
  const modeLabel = st.mt5_available
    ? `<span class="badge badge-pass">MT5 Worker Sẵn Sàng (${escHtml(st.execution_mode)})</span>`
    : `<span class="badge badge-fail">Chưa tìm thấy MetaTrader5 Python</span>`;

  mt5Banner.innerHTML = `
    <div class="row" style="margin-bottom:6px;">
      ${modeLabel}
      <span class="badge badge-info">${existCount} bảng hiện có</span>
      ${shortList.length ? `<span class="badge badge-warn">Ít nến: ${escHtml(shortList.join(", "))}</span>` : ""}
    </div>
    <div>Hãy đảm bảo ứng dụng <strong>MetaTrader 5 Terminal</strong> đang mở trên Windows trước khi bấm cập nhật.</div>
  `;
  mt5MissingLabel.textContent = missList.length
    ? `Tạo & tải thêm ${missList.length} bảng còn thiếu (${missList.join(", ")})`
    : "Tất cả 14 bảng chuẩn đã có trong market_data.db";
  mt5IncludeMissing.checked = missList.length > 0;
  renderIcons();
}

async function openMt5Modal() {
  mt5Modal.hidden = false;
  mt5ResultsWrap.innerHTML = "";
  mt5Banner.textContent = "Đang kiểm tra trạng thái MT5 và các bảng trong market_data.db...";
  try {
    const resp = await apiGet("/api/mt5/status");
    renderMt5Status(resp.status);
  } catch (err) {
    mt5Banner.innerHTML = `<span class="neg">Lỗi kiểm tra trạng thái: ${escHtml(err.message)}</span>`;
  }
}

function closeMt5Modal() {
  mt5Modal.hidden = true;
}

document.getElementById("open-mt5-modal-btn")?.addEventListener("click", openMt5Modal);
document.getElementById("close-mt5-modal-btn")?.addEventListener("click", closeMt5Modal);
document.getElementById("cancel-mt5-modal-btn")?.addEventListener("click", closeMt5Modal);
mt5Modal?.addEventListener("click", (e) => {
  if (e.target === mt5Modal) closeMt5Modal();
});

mt5RunBtn?.addEventListener("click", async () => {
  mt5RunBtn.disabled = true;
  setBusy(true, "Đang kéo dữ liệu từ MT5...");
  mt5ResultsWrap.innerHTML = `<div class="empty-state">Đang kết nối MetaTrader 5 và cập nhật các bảng vào market_data.db...</div>`;
  try {
    const res = await fetch("/api/mt5/update", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({
        include_missing_recommended: mt5IncludeMissing.checked,
        custom_tables: mt5CustomInput.value,
      }),
    });
    const body = await res.json();
    if (body.datasets) {
      state.datasets = body.datasets;
      renderDatasetDropdown();
    }
    if (body.status) {
      renderMt5Status(body.status);
    }

    const rows = body.results || [];
    if (!rows.length) {
      mt5ResultsWrap.innerHTML = `<div class="empty-state neg">${escHtml(body.error || "Không thể kết nối MT5.")}</div>`;
      toast(body.error || "Cập nhật MT5 thất bại", "error");
    } else {
      const sum = body.summary || {};
      mt5ResultsWrap.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Bảng</th>
              <th>Trạng Thái</th>
              <th>Thêm Mới</th>
              <th>Tổng Nến</th>
              <th>Nến Mới Nhất / Lỗi</th>
            </tr>
          </thead>
          <tbody>
            ${rows
              .map(
                (r) => `
              <tr>
                <td class="mono">${escHtml(r.table)}</td>
                <td><span class="badge ${r.ok ? "badge-pass" : "badge-fail"}">${r.ok ? "OK" : "LỖI"}</span></td>
                <td class="num ${r.added_rows > 0 ? "pos" : ""}">+${r.added_rows ?? 0}</td>
                <td class="num">${r.total_rows ?? 0}</td>
                <td class="num">${r.ok ? escHtml((r.latest_time || "").slice(0, 16)) : `<span class="neg">${escHtml(r.error)}</span>`}</td>
              </tr>
            `
              )
              .join("")}
          </tbody>
        </table>
      `;
      toast(
        `MT5: Thành công ${sum.succeeded ?? 0}/${sum.requested ?? rows.length} bảng (+${sum.total_added_rows ?? 0} nến mới)`,
        body.ok ? "success" : "error"
      );
    }
  } catch (err) {
    mt5ResultsWrap.innerHTML = `<div class="empty-state neg">${escHtml(err.message)}</div>`;
    toast(err.message, "error");
  } finally {
    mt5RunBtn.disabled = false;
    setBusy(false);
    renderIcons();
  }
});

bootstrap();
