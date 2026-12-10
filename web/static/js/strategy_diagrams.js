/**
 * Vector SVG Candlestick & Indicator Diagrams for all 15 Built-in Strategies.
 * Zero external assets, instant OLED Dark Mode rendering.
 */

function candleSvg(x, o, h, l, c, w = 14) {
  const up = c <= o; // SVG y-axis is inverted (smaller y = higher price)
  const col = up ? "#22C55E" : "#EF4444";
  const top = Math.min(o, c);
  const bodyH = Math.max(3, Math.abs(c - o));
  return `
    <line x1="${x}" y1="${h}" x2="${x}" y2="${l}" stroke="${col}" stroke-width="1.6"/>
    <rect x="${x - w / 2}" y="${top}" width="${w}" height="${bodyH}" rx="1.5" fill="${col}"/>
  `;
}

function polylineSvg(pts, color, width = 2, dash = "") {
  const d = pts.map(([x, y]) => `${x},${y}`).join(" ");
  return `<polyline fill="none" stroke="${color}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${d}"/>`;
}

function levelLine(y, label, color, x1 = 36, x2 = 650) {
  return `
    <line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="${color}" stroke-width="1.3" stroke-dasharray="5,4" opacity="0.9"/>
    <rect x="${x2 - 96}" y="${y - 10}" width="92" height="17" rx="4" fill="#0B1120" stroke="${color}" stroke-width="1"/>
    <text x="${x2 - 50}" y="${y + 2}" text-anchor="middle" fill="${color}" font-size="10" font-family="monospace" font-weight="700">${label}</text>
  `;
}

function markerSvg(x, y, type = "BUY") {
  const isBuy = type === "BUY";
  const col = isBuy ? "#22C55E" : "#EF4444";
  const arrow = isBuy
    ? `<polygon points="${x},${y} ${x - 7},${y + 12} ${x + 7},${y + 12}" fill="${col}"/>`
    : `<polygon points="${x},${y} ${x - 7},${y - 12} ${x + 7},${y - 12}" fill="${col}"/>`;
  const ty = isBuy ? y + 25 : y - 17;
  return `
    ${arrow}
    <rect x="${x - 24}" y="${ty - 11}" width="48" height="16" rx="4" fill="${col}"/>
    <text x="${x}" y="${ty + 1}" text-anchor="middle" fill="#020617" font-size="10" font-family="monospace" font-weight="700">${type}</text>
  `;
}

function wrapSvg(title, subtitle, body) {
  return `
    <svg viewBox="0 0 680 220" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg"
      style="display:block; background:#060B19; border-radius:10px; border:1px solid #1E293B;">
      <defs>
        <pattern id="qgrid" width="40" height="32" patternUnits="userSpaceOnUse">
          <path d="M 40 0 L 0 0 0 32" fill="none" stroke="rgba(51,65,85,0.22)" stroke-width="1"/>
        </pattern>
      </defs>
      <rect width="680" height="220" fill="url(#qgrid)"/>
      <text x="16" y="20" fill="#E2E8F0" font-size="11.5" font-family="monospace" font-weight="700">${title}</text>
      <text x="664" y="20" text-anchor="end" fill="#94A3B8" font-size="10.5" font-family="sans-serif">${subtitle}</text>
      ${body}
    </svg>
  `;
}

function renderBars(bars) {
  return bars.map(([x, o, h, l, c]) => candleSvg(x, o, h, l, c)).join("");
}

export function renderStrategyDiagram(name) {
  switch (name) {
    case "ema_trend":
      return wrapSvg(
        "EMA TREND · EMA(12) cắt lên EMA(36) + ADX ≥ 18",
        "Ví dụ lệnh LONG thuận xu hướng",
        `
          ${levelLine(44, "TP (+1.1%)", "#22C55E", 260, 650)}
          ${levelLine(162, "SL (-0.45%)", "#EF4444", 260, 650)}
          ${polylineSvg([[40,148],[110,146],[180,142],[250,136],[320,126],[390,114],[460,100],[530,86],[600,72]], "#F59E0B", 2)}
          ${polylineSvg([[40,160],[110,154],[180,146],[250,134],[320,116],[390,96],[460,78],[530,64],[600,52]], "#38BDF8", 2.2)}
          ${renderBars([
            [60,152,146,162,158],[105,158,148,164,150],[150,150,140,156,144],[195,144,136,150,140],
            [240,140,126,144,128],[285,128,112,132,115],[330,115,104,122,108],[375,108,90,112,92],
            [420,92,78,98,82],[465,82,66,86,68],[510,68,54,74,56],[555,56,42,60,46]
          ])}
          ${markerSvg(285, 136, "BUY")}
          <text x="50" y="204" fill="#38BDF8" font-size="10.5" font-family="monospace">— EMA(12)</text>
          <text x="135" y="204" fill="#F59E0B" font-size="10.5" font-family="monospace">— EMA(36)</text>
          <text x="230" y="204" fill="#4ADE80" font-size="10.5" font-family="monospace">ADX(14) = 24.5 ≥ 18</text>
        `
      );

    case "donchian_breakout":
      return wrapSvg(
        "DONCHIAN BREAKOUT · Phá đỉnh kênh 20 nến",
        "Turtle Breakout LONG",
        `
          <rect x="40" y="96" width="320" height="62" fill="rgba(56,189,248,0.08)" stroke="#38BDF8" stroke-width="1.2" stroke-dasharray="4,3"/>
          ${levelLine(44, "TP (+2.0%)", "#22C55E", 340, 650)}
          ${levelLine(158, "SL / Exit 10", "#EF4444", 340, 650)}
          ${renderBars([
            [65,134,112,144,118],[110,118,102,130,126],[155,126,114,148,142],[200,142,120,152,124],
            [245,124,104,132,108],[290,108,100,126,120],[335,120,100,128,104],
            [380,104,76,108,80],[425,80,68,88,72],[470,72,56,78,60],[515,60,42,64,46]
          ])}
          ${markerSvg(380, 114, "BUY")}
          <text x="50" y="90" fill="#38BDF8" font-size="10.5" font-family="monospace">Đỉnh Donchian(20)</text>
        `
      );

    case "mean_reversion":
      return wrapSvg(
        "MEAN REVERSION · Giá lệch < -2 Std (Z-Score ≤ -2.0)",
        "Hồi quy về trục giữa SMA(20)",
        `
          ${polylineSvg([[40,108],[640,108]], "#94A3B8", 1.6, "5,4")}
          ${polylineSvg([[40,62],[640,62]], "#38BDF8", 1.3)}
          ${polylineSvg([[40,154],[640,154]], "#38BDF8", 1.3)}
          ${levelLine(108, "TP = SMA20", "#22C55E", 320, 650)}
          ${levelLine(188, "SL cứng", "#EF4444", 320, 650)}
          ${renderBars([
            [70,104,90,116,112],[115,112,100,124,102],[160,102,88,112,94],[205,94,90,126,122],
            [250,122,118,148,144],[295,144,140,176,166],[340,166,144,172,148],
            [385,148,128,154,132],[430,132,114,138,118],[475,118,104,122,108]
          ])}
          ${markerSvg(295, 178, "BUY")}
          <text x="48" y="56" fill="#38BDF8" font-size="10" font-family="monospace">+2 Std</text>
          <text x="48" y="168" fill="#38BDF8" font-size="10" font-family="monospace">-2 Std (Z ≤ -2)</text>
        `
      );

    case "rsi_bollinger_range":
      return wrapSvg(
        "RSI + BOLLINGER RANGE · Chạm BB Upper + RSI ≥ 70 + ADX ≤ 28",
        "Đảo chiều biên ngang SHORT",
        `
          <rect x="40" y="64" width="600" height="96" fill="rgba(245,158,11,0.06)"/>
          ${polylineSvg([[40,64],[640,64]], "#F59E0B", 1.5)}
          ${polylineSvg([[40,112],[640,112]], "#94A3B8", 1.3, "4,4")}
          ${polylineSvg([[40,160],[640,160]], "#F59E0B", 1.5)}
          ${levelLine(38, "SL (-0.45%)", "#EF4444", 310, 650)}
          ${levelLine(112, "TP = SMA20", "#22C55E", 310, 650)}
          ${renderBars([
            [70,122,110,144,138],[115,138,118,146,120],[160,120,96,126,100],[205,100,82,108,86],
            [250,86,70,92,72],[295,72,54,76,60],[340,60,58,86,82],
            [385,82,78,104,98],[430,98,94,118,112]
          ])}
          ${markerSvg(295, 50, "SELL")}
          <text x="48" y="198" fill="#F59E0B" font-size="10.5" font-family="monospace">RSI(14) = 73.4 ≥ 70 · ADX(14) = 19.2 ≤ 28 (Sideway)</text>
        `
      );

    case "sr_box_range":
      return wrapSvg(
        "SR BOX RANGE · Phản ứng tại biên Hỗ Trợ / Kháng Cự hộp 20 nến",
        "Bật từ Hỗ Trợ hộp giá",
        `
          <rect x="45" y="62" width="590" height="102" fill="rgba(56,189,248,0.06)"/>
          ${levelLine(62, "Kháng Cự (TP)", "#22C55E", 45, 650)}
          ${levelLine(164, "Hỗ Trợ hộp", "#38BDF8", 45, 650)}
          ${levelLine(190, "SL ngoài hộp", "#EF4444", 280, 650)}
          ${renderBars([
            [80,96,68,106,74],[130,74,66,112,106],[180,106,100,142,136],[230,136,130,164,158],
            [280,158,136,168,140],[330,140,114,146,118],[380,118,92,124,96],[430,96,64,102,68]
          ])}
          ${markerSvg(280, 174, "BUY")}
        `
      );

    case "macd_momentum":
      return wrapSvg(
        "MACD MOMENTUM · Histogram cắt dương + ROC ≥ +0.2%",
        "Bắt gia tốc xung lượng LONG",
        `
          ${levelLine(42, "TP (+1.1%)", "#22C55E", 280, 650)}
          ${levelLine(140, "SL (-0.45%)", "#EF4444", 280, 650)}
          ${renderBars([
            [70,118,112,132,128],[120,128,116,134,122],[170,122,108,128,112],
            [220,112,96,116,98],[270,98,82,104,84],[320,84,66,90,68],[370,68,52,74,56],[420,56,42,60,46]
          ])}
          ${markerSvg(220, 120, "BUY")}
          <line x1="45" y1="186" x2="640" y2="186" stroke="#475569" stroke-width="1"/>
          <rect x="64" y="186" width="12" height="16" fill="#EF4444"/>
          <rect x="114" y="186" width="12" height="10" fill="#EF4444"/>
          <rect x="164" y="186" width="12" height="4" fill="#EF4444"/>
          <rect x="214" y="176" width="12" height="10" fill="#22C55E"/>
          <rect x="264" y="168" width="12" height="18" fill="#22C55E"/>
          <rect x="314" y="162" width="12" height="24" fill="#22C55E"/>
          <rect x="364" y="158" width="12" height="28" fill="#22C55E"/>
          <text x="430" y="198" fill="#4ADE80" font-size="10.5" font-family="monospace">MACD Hist > 0 &amp; ROC = +0.28%</text>
        `
      );

    case "squeeze_momentum":
      return wrapSvg(
        "SQUEEZE MOMENTUM · Nén BB trong Keltner (≥ 2 nến) → Bung sóng",
        "Volatility Expansion LONG",
        `
          <rect x="75" y="102" width="215" height="36" rx="6" fill="rgba(167,139,250,0.18)" stroke="#A78BFA" stroke-width="1.4" stroke-dasharray="4,3"/>
          <text x="182" y="95" text-anchor="middle" fill="#A78BFA" font-size="10.5" font-family="monospace" font-weight="700">SQUEEZE (NÉN BIẾN ĐỘNG)</text>
          ${levelLine(42, "TP (+1.1%)", "#22C55E", 310, 650)}
          ${levelLine(152, "SL đáy nén", "#EF4444", 310, 650)}
          ${renderBars([
            [105,118,110,128,122],[150,122,112,130,116],[195,116,108,126,120],[240,120,112,128,115],
            [305,115,78,120,82],[355,82,66,88,68],[405,68,52,74,56],[455,56,40,60,44]
          ])}
          ${markerSvg(305, 126, "BUY")}
        `
      );

    case "atr_volume_breakout":
      return wrapSvg(
        "ATR VOLUME BREAKOUT · Phá đáy 16 nến + Thân ≥ 1×ATR + Vol ≥ 1×TB",
        "Institutional Breakout SHORT",
        `
          ${levelLine(112, "Đáy 16 nến", "#38BDF8", 45, 360)}
          ${levelLine(72, "SL (-0.45%)", "#EF4444", 330, 650)}
          ${levelLine(176, "TP (+1.1%)", "#22C55E", 330, 650)}
          ${renderBars([
            [70,92,76,106,84],[115,84,78,108,102],[160,102,86,110,90],[205,90,82,108,104],
            [250,104,92,112,96],[295,96,90,112,106],
            [350,106,104,148,144],[400,144,136,160,156],[450,156,148,178,174]
          ])}
          ${markerSvg(350, 98, "SELL")}
          <rect x="64" y="196" width="12" height="14" fill="rgba(148,163,184,0.4)"/>
          <rect x="109" y="194" width="12" height="16" fill="rgba(148,163,184,0.4)"/>
          <rect x="154" y="198" width="12" height="12" fill="rgba(148,163,184,0.4)"/>
          <rect x="199" y="195" width="12" height="15" fill="rgba(148,163,184,0.4)"/>
          <rect x="244" y="197" width="12" height="13" fill="rgba(148,163,184,0.4)"/>
          <rect x="289" y="193" width="12" height="17" fill="rgba(148,163,184,0.4)"/>
          <rect x="344" y="178" width="14" height="32" fill="#EF4444"/>
          <text x="366" y="205" fill="#F87171" font-size="10.5" font-family="monospace">Vol đột biến (1.4×TB) + Thân 1.25×ATR</text>
        `
      );

    case "pending_stop_breakout":
      return wrapSvg(
        "PENDING STOP BREAKOUT · Đặt lệnh chờ Sell Stop ngoài hộp 14 nến",
        "Tự hủy sau 3 nến nếu không khớp",
        `
          <rect x="60" y="76" width="240" height="46" fill="rgba(56,189,248,0.08)" stroke="#38BDF8" stroke-width="1.3"/>
          <text x="180" y="68" text-anchor="middle" fill="#38BDF8" font-size="10" font-family="monospace">Hộp Cấu Trúc 14 nến</text>
          ${levelLine(128, "SELL STOP", "#F59E0B", 260, 440)}
          ${levelLine(88, "SL (-0.45%)", "#EF4444", 350, 650)}
          ${levelLine(184, "TP (+1.1%)", "#22C55E", 350, 650)}
          ${renderBars([
            [95,94,80,114,106],[145,106,82,118,88],[195,88,80,116,110],[245,110,88,120,94],
            [315,96,94,118,114],[365,114,112,152,146],[415,146,138,168,164],[465,164,158,186,182]
          ])}
          ${markerSvg(365, 108, "SELL")}
        `
      );

    case "ema_rsi_pullback":
      return wrapSvg(
        "EMA RSI PULLBACK · Sóng giảm EMA12 < EMA36 + Nhịp hồi RSI(3) quá mua",
        "Vào thuận xu hướng tại đỉnh nhịp hồi",
        `
          ${polylineSvg([[40,54],[140,68],[240,82],[340,96],[440,112],[540,128],[620,140]], "#F59E0B", 2)}
          ${polylineSvg([[40,70],[140,86],[240,104],[340,116],[440,134],[540,152],[620,166]], "#38BDF8", 2.2)}
          ${levelLine(80, "SL (-0.45%)", "#EF4444", 320, 650)}
          ${levelLine(184, "TP (+1.1%)", "#22C55E", 320, 650)}
          ${renderBars([
            [70,76,72,98,94],[120,94,90,118,112],[170,112,108,136,130],
            [220,130,112,134,116],[270,116,96,120,102],
            [325,102,96,128,124],[375,124,118,152,148],[425,148,142,172,166],[475,166,160,188,182]
          ])}
          ${markerSvg(325, 92, "SELL")}
          <text x="50" y="204" fill="#38BDF8" font-size="10.5" font-family="monospace">— EMA(12) &lt; EMA(36)</text>
          <text x="215" y="204" fill="#F59E0B" font-size="10.5" font-family="monospace">Nhịp hồi kéo RSI(3) &gt; 85 → SELL</text>
        `
      );

    case "limit_ema_pullback":
      return wrapSvg(
        "LIMIT EMA PULLBACK · Đặt BUY LIMIT đón giá hồi chạm đúng EMA(12)",
        "Giảm trượt giá · Top #1 OOS XAUUSD M15",
        `
          ${polylineSvg([[40,168],[160,154],[280,140],[400,124],[520,108],[620,94]], "#F59E0B", 2)}
          ${polylineSvg([[40,150],[160,134],[280,118],[400,102],[520,86],[620,72]], "#38BDF8", 2.2)}
          ${levelLine(110, "BUY LIMIT", "#38BDF8", 250, 420)}
          ${levelLine(44, "TP (+1.1%)", "#22C55E", 340, 650)}
          ${levelLine(152, "SL sau EMA36", "#EF4444", 340, 650)}
          ${renderBars([
            [70,146,130,150,134],[120,134,116,138,120],[170,120,102,126,106],[220,106,88,112,92],
            [270,92,90,114,104],[325,104,84,114,88],[380,88,68,94,72],[435,72,54,78,58],[490,58,42,64,46]
          ])}
          ${markerSvg(325, 120, "BUY")}
          <text x="50" y="204" fill="#38BDF8" font-size="10.5" font-family="monospace">Râu nến chạm EMA(12) khớp BUY LIMIT (hạn 3 nến)</text>
        `
      );

    case "gap_fade":
      return wrapSvg(
        "GAP FADE · Gap tăng mở cửa (0.4–3×ATR) → Đánh ngược chiều lấp Gap",
        "Mở phiên / Chứng khoán / Đầu tuần",
        `
          <rect x="225" y="72" width="120" height="58" fill="rgba(245,158,11,0.16)" stroke="#F59E0B" stroke-width="1.2" stroke-dasharray="4,3"/>
          <text x="285" y="105" text-anchor="middle" fill="#F59E0B" font-size="10.5" font-family="monospace" font-weight="700">OPENING GAP</text>
          ${levelLine(46, "SL trên đỉnh", "#EF4444", 340, 650)}
          ${levelLine(132, "TP = Close cũ", "#22C55E", 220, 650)}
          ${renderBars([
            [80,148,132,156,138],[135,138,126,146,134],[190,134,124,142,132],
            [355,70,56,88,82],[410,82,78,108,104],[465,104,98,124,120],[520,120,116,136,132]
          ])}
          ${markerSvg(355, 54, "SELL")}
        `
      );

    case "gap_and_go":
      return wrapSvg(
        "GAP AND GO · Gap tăng ≥ 0.5×ATR + Nến đầu tiếp diễn mạnh",
        "Breakaway Gap Continuation",
        `
          <rect x="210" y="114" width="105" height="36" fill="rgba(34,197,94,0.14)" stroke="#22C55E" stroke-width="1.2" stroke-dasharray="4,3"/>
          <text x="262" y="136" text-anchor="middle" fill="#4ADE80" font-size="10" font-family="monospace">GAP ≥ 0.5 ATR</text>
          ${levelLine(42, "TP (≥ 2R)", "#22C55E", 320, 650)}
          ${levelLine(132, "SL nửa Gap", "#EF4444", 320, 650)}
          ${renderBars([
            [80,164,152,174,156],[135,156,148,166,152],[190,152,144,162,150],
            [335,114,84,118,88],[390,88,68,94,72],[445,72,54,78,58],[500,58,40,64,44]
          ])}
          ${markerSvg(335, 124, "BUY")}
        `
      );

    case "vwap_ema_scalper":
      return wrapSvg(
        "VWAP EMA SCALPER · Giá > VWAP(16) + EMA(5) cắt lên EMA(13)",
        "Lướt sóng nhanh (Cần tài khoản phí thấp)",
        `
          ${polylineSvg([[40,148],[160,144],[280,138],[400,132],[520,126],[620,120]], "#A78BFA", 2.2)}
          ${polylineSvg([[40,138],[160,134],[280,122],[400,104],[520,88],[620,76]], "#F59E0B", 1.6)}
          ${polylineSvg([[40,144],[160,136],[280,114],[400,90],[520,74],[620,62]], "#38BDF8", 1.8)}
          ${levelLine(58, "TP nhanh", "#22C55E", 290, 650)}
          ${levelLine(142, "SL gọn", "#EF4444", 290, 650)}
          ${renderBars([
            [85,142,132,150,136],[145,136,126,144,130],[205,130,118,136,122],
            [265,122,102,126,106],[325,106,88,112,92],[385,92,76,98,80],[445,80,62,86,66],[505,66,56,72,60]
          ])}
          ${markerSvg(265, 130, "BUY")}
          <text x="50" y="204" fill="#A78BFA" font-size="10.5" font-family="monospace">— Rolling VWAP(16)</text>
          <text x="195" y="204" fill="#38BDF8" font-size="10.5" font-family="monospace">— EMA(5) / EMA(13)</text>
        `
      );

    case "wick_rejection_scalper":
      return wrapSvg(
        "WICK REJECTION SCALPER · Râu nến dài từ chối quanh VWAP (≤ 3 nến)",
        "Pinbar Rejection + Time Stop",
        `
          ${polylineSvg([[40,126],[640,126]], "#A78BFA", 2.2)}
          ${levelLine(68, "TP nhanh", "#22C55E", 290, 650)}
          ${levelLine(178, "SL ngoài râu", "#EF4444", 290, 650)}
          ${renderBars([
            [90,116,102,128,122],[150,122,110,132,114],[210,114,108,136,128],
            [285,126,112,172,116],
            [355,116,92,120,96],[425,96,74,100,78],[495,78,66,86,70]
          ])}
          ${markerSvg(285, 178, "BUY")}
          <text x="50" y="204" fill="#A78BFA" font-size="10.5" font-family="monospace">— VWAP(16) · Nến quét râu dưới dài rồi rút lên → Đóng tối đa sau 3 nến</text>
        `
      );

    default:
      return "";
  }
}
