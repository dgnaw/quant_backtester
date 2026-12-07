/**
 * View 4: 15 Built-in Strategies Catalog
 */
import { escHtml, renderIcons } from "../api.js";

export function mountStrategyCatalog(root, ctx) {
  const families = ["ALL", ...new Set(ctx.state.strategies.map((s) => s.family))];
  let activeFam = "ALL";
  let query = "";

  root.innerHTML = `
    <section class="panel stack" aria-label="Bộ lọc thư viện chiến lược">
      <div class="panel-header" style="margin-bottom:0;">
        <div class="row" id="cat-family-tabs">
          ${families
            .map(
              (f) =>
                `<button type="button" class="btn btn-sm ${f === "ALL" ? "btn-primary" : "btn-secondary"}" data-fam="${escHtml(f)}">${escHtml(f)}</button>`
            )
            .join("")}
        </div>
        <input id="cat-search" type="text" class="input-text" style="width:240px;" placeholder="Tìm tên chiến lược hoặc mô tả..." />
      </div>
    </section>

    <section id="cat-grid" class="catalog-grid" aria-label="Danh sách chiến lược"></section>
  `;

  const gridEl = root.querySelector("#cat-grid");
  const tabsEl = root.querySelector("#cat-family-tabs");
  const searchEl = root.querySelector("#cat-search");

  function draw() {
    const q = query.trim().toLowerCase();
    const list = ctx.state.strategies.filter((s) => {
      const famOk = activeFam === "ALL" || s.family === activeFam;
      const qOk = !q || s.name.toLowerCase().includes(q) || s.subtitle.toLowerCase().includes(q) || s.family.toLowerCase().includes(q);
      return famOk && qOk;
    });

    if (!list.length) {
      gridEl.innerHTML = `<div class="panel empty-state" style="grid-column:1/-1;">Không tìm thấy chiến lược phù hợp.</div>`;
      return;
    }

    gridEl.innerHTML = list
      .map(
        (s) => `
      <article class="strategy-card">
        <div class="row" style="justify-content:space-between;">
          <span class="badge badge-info">${escHtml(s.family)}</span>
          <span class="badge badge-muted">${escHtml(s.mode)}</span>
        </div>
        <div>
          <h3 class="mono" style="margin:0; font-size:15px;">${escHtml(s.name)}</h3>
          <p style="margin:4px 0 0; font-size:12.5px; color:var(--color-muted-foreground);">${escHtml(s.subtitle)}</p>
        </div>
        <div class="row" style="font-size:11.5px; color:var(--color-muted-foreground);">
          <span class="mono">Warmup: ${s.warmup_period} nến</span>
          <span>·</span>
          <span class="mono">${s.parameters.length} tham số</span>
        </div>
        <button type="button" class="btn btn-secondary btn-sm btn-full" data-open-strat="${escHtml(s.name)}">
          <i data-lucide="arrow-right"></i>
          <span>Mở trong Backtest Lab</span>
        </button>
      </article>
    `
      )
      .join("");

    for (const btn of gridEl.querySelectorAll("[data-open-strat]")) {
      btn.addEventListener("click", () => {
        ctx.state.selectedStrategy = btn.dataset.openStrat;
        ctx.navigate("lab");
      });
    }
    renderIcons();
  }

  tabsEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-fam]");
    if (!btn) return;
    activeFam = btn.dataset.fam;
    for (const b of tabsEl.querySelectorAll("[data-fam]")) {
      b.className = `btn btn-sm ${b.dataset.fam === activeFam ? "btn-primary" : "btn-secondary"}`;
    }
    draw();
  });

  searchEl.addEventListener("input", () => {
    query = searchEl.value;
    draw();
  });

  draw();
  return () => {};
}
