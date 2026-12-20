/**
 * View 5: Run History, Weekly AI Audit Reports & Export
 */
import { apiDelete, apiGet, downloadTextFile, escHtml, fmtNum, fmtPct, renderIcons } from "../api.js";

export function mountHistory(root, ctx) {
  let latestDigestMd = "";

  root.innerHTML = `
    <div class="stack">
      <section class="panel stack" aria-label="Báo cáo tuần đánh giá Regime">
        <div class="panel-header">
          <h2 class="panel-title"><i data-lucide="file-text"></i> Báo Cáo Tuần Đánh Giá Regime (AI Audit Reports)</h2>
          <div class="row" style="gap:8px;">
            <span id="wk-readiness-badge"></span>
            <button type="button" id="wk-copy-ai-btn" class="btn btn-primary btn-sm" disabled>
              <i data-lucide="copy"></i> Copy Tóm Tắt Cho AI
            </button>
            <button type="button" id="wk-refresh-btn" class="btn btn-secondary btn-sm">
              <i data-lucide="refresh-cw"></i> Làm Mới
            </button>
            <button type="button" id="wk-clear-btn" class="btn btn-danger btn-sm" disabled>
              <i data-lucide="trash-2"></i> Xóa Tất Cả
            </button>
          </div>
        </div>
        <div id="wk-table-wrap" class="table-wrap">
          <div class="empty-state">Đang tải danh sách báo cáo tuần...</div>
        </div>
      </section>

      <section class="panel stack" aria-label="Lịch sử chạy mô phỏng">
        <div class="panel-header">
          <h2 class="panel-title"><i data-lucide="history"></i> Lịch Sử Các Lần Chạy Trong Phiên</h2>
          <div class="row" style="gap:8px;">
            <button type="button" id="hist-refresh-btn" class="btn btn-secondary btn-sm">
              <i data-lucide="refresh-cw"></i> Làm Mới
            </button>
            <button type="button" id="hist-clear-btn" class="btn btn-danger btn-sm" disabled>
              <i data-lucide="trash-2"></i> Xóa Tất Cả
            </button>
          </div>
        </div>
        <div id="hist-table-wrap" class="table-wrap">
          <div class="empty-state">Đang tải lịch sử...</div>
        </div>
      </section>
    </div>
  `;

  const wrap = root.querySelector("#hist-table-wrap");
  const refreshBtn = root.querySelector("#hist-refresh-btn");
  const histClearBtn = root.querySelector("#hist-clear-btn");
  const wkWrap = root.querySelector("#wk-table-wrap");
  const wkRefreshBtn = root.querySelector("#wk-refresh-btn");
  const wkClearBtn = root.querySelector("#wk-clear-btn");
  const wkCopyBtn = root.querySelector("#wk-copy-ai-btn");
  const wkBadge = root.querySelector("#wk-readiness-badge");

  async function loadWeeklyReports() {
    try {
      const resp = await apiGet("/api/reports/weekly?limit=4");
      const data = resp.data || {};
      const items = data.reports || [];
      const digest = data.multi_week_digest || {};
      latestDigestMd = digest.ai_prompt_markdown || "";
      wkCopyBtn.disabled = !items.length;
      wkClearBtn.disabled = !items.length;

      if (!items.length) {
        wkBadge.innerHTML = `<span class="badge badge-warn">0/3 TUẦN</span>`;
        wkWrap.innerHTML = `<div class="empty-state">Chưa có báo cáo tuần nào được lưu trong <code>reports/weekly/</code>. Hãy vào <strong>Regime Auto-Bot</strong> và bấm <strong>Xuất Báo Cáo Tuần (AI Audit)</strong>.</div>`;
        return;
      }

      wkBadge.innerHTML = digest.ready_for_tuning
        ? `<span class="badge badge-pass">ĐỦ ${items.length} TUẦN · SẴN SÀNG AI TINH CHỈNH</span>`
        : `<span class="badge badge-warn">ĐÃ LƯU ${items.length}/3 TUẦN (NÊN TÍCH LŨY THÊM)</span>`;

      wkWrap.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Tuần</th>
              <th>Dataset</th>
              <th>Return %</th>
              <th>PF</th>
              <th>Max DD %</th>
              <th>Lệnh</th>
              <th>CASH %</th>
              <th>Cờ Chẩn Đoán</th>
              <th>Thao Tác</th>
            </tr>
          </thead>
          <tbody>
            ${items
              .map((it) => {
                const ret = Number(it.total_return_pct ?? 0);
                const flags = (it.flags || []).length
                  ? it.flags.map((f) => `<span class="badge badge-warn" style="margin-right:4px;">${escHtml(f)}</span>`).join("")
                  : `<span class="badge badge-pass">HEALTHY</span>`;
                return `
                  <tr>
                    <td class="mono">${escHtml(it.week_label)}</td>
                    <td class="mono">${escHtml(it.dataset_id)}</td>
                    <td class="num ${ret >= 0 ? "pos" : "neg"}">${fmtPct(ret)}</td>
                    <td class="num">${fmtNum(it.profit_factor, 2)}</td>
                    <td class="num neg">-${fmtNum(Math.abs(it.max_drawdown_pct || 0), 2)}%</td>
                    <td class="num">${it.total_trades}</td>
                    <td class="num">${fmtNum(it.cash_time_share_pct, 1)}%</td>
                    <td>${flags}</td>
                    <td style="white-space:nowrap;">
                      <button type="button" class="btn btn-secondary btn-sm" data-wk-md="${escHtml(it.report_id)}">.MD</button>
                      <button type="button" class="btn btn-secondary btn-sm" data-wk-json="${escHtml(it.report_id)}">.JSON</button>
                      <button type="button" class="btn btn-danger btn-sm" data-wk-del="${escHtml(it.report_id)}" title="Xóa báo cáo tuần này">
                        <i data-lucide="trash-2"></i>
                      </button>
                    </td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      `;

      for (const btn of wkWrap.querySelectorAll("[data-wk-md]")) {
        btn.addEventListener("click", async () => {
          try {
            const detail = await apiGet(`/api/reports/weekly/${btn.dataset.wkMd}`);
            downloadTextFile(`${btn.dataset.wkMd}.md`, detail.item.markdown || "", "text/markdown;charset=utf-8");
          } catch (err) {
            ctx.toast(err.message, "error");
          }
        });
      }
      for (const btn of wkWrap.querySelectorAll("[data-wk-json]")) {
        btn.addEventListener("click", async () => {
          try {
            const detail = await apiGet(`/api/reports/weekly/${btn.dataset.wkJson}`);
            downloadTextFile(`${btn.dataset.wkJson}.json`, JSON.stringify(detail.item, null, 2));
          } catch (err) {
            ctx.toast(err.message, "error");
          }
        });
      }
      for (const btn of wkWrap.querySelectorAll("[data-wk-del]")) {
        btn.addEventListener("click", async () => {
          const rid = btn.dataset.wkDel;
          if (!window.confirm(`Bạn chắc chắn muốn xóa báo cáo tuần '${rid}'?`)) return;
          try {
            await apiDelete(`/api/reports/weekly/${encodeURIComponent(rid)}`);
            ctx.toast("Đã xóa báo cáo tuần.", "info");
            loadWeeklyReports();
          } catch (err) {
            ctx.toast(err.message, "error");
          }
        });
      }
      renderIcons();
    } catch (err) {
      ctx.toast(err.message, "error");
    }
  }

  async function loadHistory() {
    try {
      const resp = await apiGet("/api/history");
      const items = resp.history || [];
      histClearBtn.disabled = !items.length;
      if (!items.length) {
        wrap.innerHTML = `<div class="empty-state">Chưa có lần chạy nào trong phiên này. Hãy chạy một Backtest hoặc Regime Bot trước!</div>`;
        return;
      }
      wrap.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Run ID</th>
              <th>Loại</th>
              <th>Tiêu Đề</th>
              <th>Return %</th>
              <th>Sharpe</th>
              <th>Max DD %</th>
              <th>Thời Gian</th>
              <th>Thao Tác</th>
            </tr>
          </thead>
          <tbody>
            ${items
              .map((it) => {
                const s = it.summary || {};
                const ret = Number(s.total_return_pct ?? 0);
                return `
                <tr>
                  <td class="mono">${escHtml(it.run_id)}</td>
                  <td><span class="badge badge-info">${escHtml(it.run_type)}</span></td>
                  <td>${escHtml(it.title)}</td>
                  <td class="num ${ret >= 0 ? "pos" : "neg"}">${fmtPct(ret)}</td>
                  <td class="num">${fmtNum(s.sharpe_annual, 2)}</td>
                  <td class="num neg">-${fmtNum(Math.abs(s.max_drawdown_pct || 0), 2)}%</td>
                  <td class="num">${escHtml((it.created_at || "").slice(11, 19))} UTC</td>
                  <td style="white-space:nowrap;">
                    <button type="button" class="btn btn-secondary btn-sm" data-dl="${escHtml(it.run_id)}">
                      <i data-lucide="download"></i> JSON
                    </button>
                    <button type="button" class="btn btn-danger btn-sm" data-hist-del="${escHtml(it.run_id)}" title="Xóa lần chạy này">
                      <i data-lucide="trash-2"></i>
                    </button>
                  </td>
                </tr>
              `;
              })
              .join("")}
          </tbody>
        </table>
      `;
      for (const btn of wrap.querySelectorAll("[data-dl]")) {
        btn.addEventListener("click", async () => {
          try {
            const detail = await apiGet(`/api/history/${btn.dataset.dl}`);
            downloadTextFile(`${btn.dataset.dl}.json`, JSON.stringify(detail.item, null, 2));
          } catch (err) {
            ctx.toast(err.message, "error");
          }
        });
      }
      for (const btn of wrap.querySelectorAll("[data-hist-del]")) {
        btn.addEventListener("click", async () => {
          const rid = btn.dataset.histDel;
          if (!window.confirm(`Bạn chắc chắn muốn xóa lần chạy '${rid}' khỏi lịch sử?`)) return;
          try {
            await apiDelete(`/api/history/${encodeURIComponent(rid)}`);
            ctx.toast(`Đã xóa ${rid} khỏi lịch sử.`, "info");
            loadHistory();
          } catch (err) {
            ctx.toast(err.message, "error");
          }
        });
      }
      renderIcons();
    } catch (err) {
      ctx.toast(err.message, "error");
    }
  }

  wkCopyBtn.addEventListener("click", async () => {
    if (!latestDigestMd) return;
    try {
      await navigator.clipboard.writeText(latestDigestMd);
      ctx.toast("Đã copy bản tóm tắt đa tuần cho AI — bạn có thể dán thẳng vào khung chat!", "success");
    } catch (_) {
      downloadTextFile("weekly_ai_digest.md", latestDigestMd, "text/markdown;charset=utf-8");
      ctx.toast("Trình duyệt chặn clipboard — đã tải file weekly_ai_digest.md thay thế.", "info");
    }
  });

  refreshBtn.addEventListener("click", loadHistory);
  wkRefreshBtn.addEventListener("click", loadWeeklyReports);
  wkClearBtn.addEventListener("click", async () => {
    if (!window.confirm("Bạn chắc chắn muốn XÓA TẤT CẢ báo cáo tuần (AI Audit Reports)? Hành động này không thể hoàn tác.")) return;
    try {
      const resp = await apiDelete("/api/reports/weekly");
      ctx.toast(`Đã xóa toàn bộ ${resp.deleted_count ?? 0} báo cáo tuần.`, "info");
      loadWeeklyReports();
    } catch (err) {
      ctx.toast(err.message, "error");
    }
  });
  histClearBtn.addEventListener("click", async () => {
    if (!window.confirm("Bạn chắc chắn muốn XÓA TẤT CẢ lịch sử các lần chạy? Hành động này không thể hoàn tác.")) return;
    try {
      const resp = await apiDelete("/api/history");
      ctx.toast(`Đã xóa toàn bộ ${resp.deleted_count ?? 0} lần chạy trong lịch sử.`, "info");
      loadHistory();
    } catch (err) {
      ctx.toast(err.message, "error");
    }
  });
  loadWeeklyReports();
  loadHistory();
  renderIcons();
  return () => {};
}
