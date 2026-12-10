/**
 * REST API client & shared formatting helpers for QuantBacktester Pro.
 */

export async function apiGet(path) {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  const body = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
  if (!res.ok || body.ok === false) {
    throw new Error(body.error || `Request failed (${res.status})`);
  }
  return body;
}

export async function apiPost(path, payload, options = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload || {}),
    signal: options.signal,
  });
  const body = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
  if (!res.ok || body.ok === false) {
    throw new Error(body.error || `Request failed (${res.status})`);
  }
  return body;
}

export async function apiDelete(path) {
  const res = await fetch(path, {
    method: "DELETE",
    headers: { Accept: "application/json" },
  });
  const body = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
  if (!res.ok || body.ok === false) {
    throw new Error(body.error || `Request failed (${res.status})`);
  }
  return body;
}

export function isAbortError(err) {
  return !!err && (err.name === "AbortError" || String(err.message || "").toLowerCase().includes("aborted"));
}

export async function apiUploadCsv(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/datasets/upload", { method: "POST", body: form });
  const body = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
  if (!res.ok || body.ok === false) {
    throw new Error(body.error || `Upload failed (${res.status})`);
  }
  return body.dataset;
}

export function fmtPct(val, digits = 2) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "0.00%";
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}%`;
}

export function fmtNum(val, digits = 2) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

export function fmtMoney(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "$0.00";
  const sign = n < 0 ? "-" : "";
  return `${sign}$${Math.abs(n).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function downloadTextFile(filename, content, mime = "application/json") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function tradesToCsv(trades) {
  const cols = ["trade_no", "side", "entry_time", "exit_time", "entry_price", "exit_price", "quantity", "net_pnl", "return_pct", "exit_reason"];
  const lines = [cols.join(",")];
  for (const t of trades || []) {
    lines.push(cols.map((c) => JSON.stringify(t[c] ?? "")).join(","));
  }
  return lines.join("\n");
}

export function renderIcons() {
  if (window.lucide && typeof window.lucide.createIcons === "function") {
    window.lucide.createIcons();
  }
}
