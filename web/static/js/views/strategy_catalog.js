/**
 * View 4: 15 Built-in Strategies Catalog with Interactive 7-Section Anatomy Modal
 */
import { escHtml, renderIcons } from "../api.js";
import { renderStrategyDiagram } from "../strategy_diagrams.js";

const STRATEGY_GUIDES = {
  ema_trend: {
    coreEdge: "Khai thác quán tính xu hướng kéo dài (Trend Persistence): khi lực mua/bán áp đảo khiến đường trung bình ngắn vượt xa đường trung bình dài và cường độ xu hướng (ADX) xác nhận, giá có xác suất cao tiếp diễn theo chiều chính.",
    context: "Tối ưu khi thị trường có xu hướng rõ ràng (BULL_TREND / BEAR_TREND). Tránh thị trường đi ngang biên hẹp (SIDEWAYS). Phù hợp nhất trên M15, H1, H4 cho XAUUSD, FX chính và Crypto.",
    tools: "EMA nhanh (12), EMA chậm (36), ADX(14) với ngưỡng xác nhận xu hướng ≥ 18.",
    entry: "LONG: EMA(12) cắt lên trên EMA(36) và ADX(14) ≥ 18. SHORT: EMA(12) cắt xuống dưới EMA(36) và ADX(14) ≥ 18. Khớp lệnh tại giá mở cửa nến tiếp theo.",
    exitRisk: "SL đặt theo % cố định (vd 0.45%–0.5% trên M15) hoặc dưới đáy gần nhất; TP theo R:R ≥ 1:2 (1.1%–1.5%) hoặc thoát khi EMA cắt ngược chiều. Hủy kèo nếu ADX tụt xuống dưới 18 trước khi kích hoạt.",
    example: "XAUUSD M15: EMA12 cắt lên EMA36 tại 3616.10 khi ADX = 24.5 → Entry LONG 3616.10, SL 3599.80 (-0.45%, -16.3 giá), TP 3655.90 (+1.1%, +39.8 giá) → Chạm TP ăn +2.44R.",
    weaknessFilter: "Cạm bẫy: tín hiệu cắt nhiễu liên tục (whipsaw) khi giá đi ngang. Mẹo lọc: chỉ vào khi khoảng cách EMA12–EMA36 mở rộng dần và kết hợp Regime Detector ở chế độ BULL/BEAR.",
  },
  donchian_breakout: {
    coreEdge: "Khai thác hiện tượng phá vỡ cấu trúc (Turtle Breakout): khi giá vượt đỉnh/đáy N phiên, các lệnh dừng lỗ phía đối diện bị quét tạo thanh khoản đẩy giá đi xa theo hướng mới.",
    context: "Tối ưu khi thị trường chuyển từ tích lũy sang xu hướng lớn hoặc có sóng tin tức mạnh. Tránh thị trường sideway giật râu 2 đầu. Khung tối ưu: H1, H4, D1 (M15 cần lọc nhiễu kỹ).",
    tools: "Kênh Donchian Entry (20 nến: High 20 / Low 20) và Kênh Donchian Exit (10 nến).",
    entry: "LONG: Giá đóng cửa vượt đỉnh cao nhất 20 nến gần nhất. SHORT: Giá đóng cửa phá xuống dưới đáy thấp nhất 20 nến gần nhất.",
    exitRisk: "SL ban đầu đặt theo % cố định (0.5%–1.0%) hoặc đối diện biên giữa; thoát lệnh tự động khi giá chạm kênh Exit 10 nến ngược chiều hoặc đạt TP. Hủy kèo nếu nến rút râu đóng ngược vào trong kênh.",
    example: "XAUUSD H1: Đỉnh 20 nến tại 3660.00, nến đóng tại 3664.50 → Entry LONG 3664.50, SL 3627.85 (-1.0%), TP 3737.80 (+2.0%) → Giá chạy theo sóng lên chạm TP (+2R).",
    weaknessFilter: "Cạm bẫy: phá vỡ giả (Fake Breakout) quét râu ngay đỉnh/đáy kênh. Mẹo lọc: chỉ nhận nến phá vỡ đóng cửa gần đỉnh/đáy nến kèm Volume vượt trung bình 20 phiên.",
  },
  mean_reversion: {
    coreEdge: "Khai thác tính hồi quy về giá trị trung bình (Statistical Mean Reversion): khi giá bị đẩy lệch quá 2 độ lệch chuẩn trong ngắn hạn do tâm lý cực đoan, dòng tiền chốt lời kéo giá quay về trục trung bình.",
    context: "Tối ưu trong thị trường đi ngang (SIDEWAYS_LOW_VOL / SIDEWAYS_HIGH_VOL). Tuyệt đối tránh khi có xu hướng một chiều mạnh (ADX > 30). Phù hợp M15, H1 trên XAUUSD và các cặp FX biên độ ổn định.",
    tools: "SMA(20) làm trục trung bình, Độ lệch chuẩn Std(20) tính Z-Score với ngưỡng ±2.0.",
    entry: "LONG: Giá giảm xuống dưới SMA(20) - 2.0×Std (Z-Score ≤ -2.0). SHORT: Giá tăng vượt trên SMA(20) + 2.0×Std (Z-Score ≥ +2.0).",
    exitRisk: "SL cứng bắt buộc (0.4%–0.6% trên M15) để tránh gồng lỗ khi thị trường đột ngột tạo trend; TP tại trục giữa SMA(20) hoặc mức % cố định. Hủy kèo nếu giá phá tiếp quá 3×Std kèm nến thân dài.",
    example: "XAUUSD M15 sideway: SMA20 = 3650.00, biên dưới -2 Std = 3636.00, nến đóng 3634.50 → Entry LONG 3634.50, SL 3618.10 (-0.45%), TP 3650.00 (+15.5 giá) → Giá hồi về trục giữa chốt lời.",
    weaknessFilter: "Cạm bẫy: bắt dao rơi khi thị trường bắt đầu breakout mạnh (band walk). Mẹo lọc: khóa chiến lược khi ADX(14) > 25 hoặc chỉ chạy khi Regime = SIDEWAYS.",
  },
  rsi_bollinger_range: {
    coreEdge: "Kết hợp đồng thuận 2 lớp quá mua/quá bán (Biên độ giá Bollinger + Động lượng RSI) trong môi trường không có xu hướng (ADX thấp) để bắt điểm đảo chiều xác suất cao.",
    context: "Tối ưu cho SIDEWAYS_LOW_VOL và SIDEWAYS_RANGE. Tránh hoàn toàn khi thị trường có trend mạnh (ADX > 28 tự động khóa). Khung tối ưu: M15, H1 trên XAUUSD và FX.",
    tools: "Bollinger Bands(20, 1.8), RSI(14) ngưỡng quá bán ≤ 30 / quá mua ≥ 70, ADX(14) tối đa ≤ 28.",
    entry: "LONG: Close ≤ BB Lower + RSI ≤ 30 + ADX ≤ 28. SHORT: Close ≥ BB Upper + RSI ≥ 70 + ADX ≤ 28.",
    exitRisk: "SL cố định 0.45%–0.6% ngoài biên Bollinger; TP tại đường giữa BB (SMA20) hoặc khi RSI trở về vùng trung tính 50. Hủy kèo nếu ADX vượt 28 trước khi đóng nến.",
    example: "XAUUSD M15: ADX = 19.2, Close = 3698.90 ≥ BB Upper (3697.50), RSI = 73.4 → Entry SHORT 3698.90, SL 3715.55 (-0.45%), TP 3678.00 → Giá hồi về SMA20 đạt +1.25R.",
    weaknessFilter: "Cạm bẫy: thị trường đang đi ngang bất ngờ ra tin phá biên kéo ADX tăng vọt. Mẹo lọc: tránh vào lệnh trước giờ tin đỏ (CPI, Non-Farm, FOMC) 15–30 phút.",
  },
  sr_box_range: {
    coreEdge: "Khai thác vùng thanh khoản tích lũy tại Hỗ trợ / Kháng cự (Support/Resistance Box): dòng tiền giới hạn (limit orders) thường phòng thủ 2 biên hộp giá trong pha đi ngang.",
    context: "Chỉ dùng khi thị trường đi ngang biên rộng rõ rệt (SIDEWAYS). Tránh thị trường biến động nhiễu cao trên M15 vàng (dễ bị quét biên hộp). Hợp hơn với H1, H4.",
    tools: "Hộp giá Lookback 20 nến (Đỉnh kháng cự = High 20, Đáy hỗ trợ = Low 20), ADX(14) ≤ 28.",
    entry: "LONG: Giá chạm vùng biên dưới hộp hỗ trợ khi ADX ≤ 28 và xuất hiện lực bật lên. SHORT: Giá chạm biên trên hộp kháng cự khi ADX ≤ 28 và bị từ chối.",
    exitRisk: "SL đặt ngay ngoài biên hộp (0.4%–0.8%); TP tại biên đối diện của hộp giá hoặc giữa hộp. Hủy kèo ngay nếu nến đóng cửa phá vỡ hoàn toàn ra ngoài hộp.",
    example: "XAUUSD H1: Hộp 20 nến từ 3620 đến 3665, ADX = 17. Giá chạm 3622 bật lên → Entry LONG 3624.00, SL 3608.00 (-16 giá), TP 3660.00 (+36 giá) → Chạm gần đỉnh hộp lãi +2.25R.",
    weaknessFilter: "Cạm bẫy: quét thanh khoản giả ngoài biên hộp (Stop Hunt) rồi mới quay đầu, hoặc phí giao dịch bào mòn khi biên hộp quá hẹp. Mẹo lọc: chỉ đánh khi độ rộng hộp ≥ 3 × ATR.",
  },
  macd_momentum: {
    coreEdge: "Bắt gia tốc dòng tiền (Momentum Acceleration): khi cả MACD Histogram đổi chiều tăng tốc và tốc độ thay đổi giá (ROC) vượt ngưỡng, sóng đẩy ngắn hạn có quán tính tiếp diễn mạnh.",
    context: "Tối ưu đầu sóng xu hướng và các pha biến động trung bình–cao (BULL/BEAR). Tránh thị trường đi ngang thanh khoản thấp (phiên Á hẹp). Hợp M15, H1.",
    tools: "MACD(10, 24, 9) và Rate of Change (ROC) với ngưỡng kích hoạt ±0.2%.",
    entry: "LONG: MACD Histogram cắt lên dương (> 0) và ROC ≥ +0.2%. SHORT: MACD Histogram cắt xuống âm (< 0) và ROC ≤ -0.2%.",
    exitRisk: "SL cố định 0.45%–0.6% (M15); TP theo R:R ≥ 1:2 hoặc thoát khi MACD Histogram suy yếu/đổi dấu. Hủy kèo nếu ROC quay về 0 trước khi đóng nến.",
    example: "XAUUSD M15: MACD Hist chuyển từ -0.4 lên +0.9, ROC = +0.28% tại 3705.00 → Entry LONG 3705.00, SL 3688.30 (-0.45%), TP 3745.75 (+1.1%) → Sóng đẩy đạt TP.",
    weaknessFilter: "Cạm bẫy: vào trễ ở cuối nhịp đẩy khi giá đã chạy quá xa EMA. Mẹo lọc: chỉ nhận tín hiệu khi giá cách EMA(36) không quá 2 × ATR.",
  },
  squeeze_momentum: {
    coreEdge: "Khai thác chu kỳ Nén → Bung biến động (Volatility Contraction → Expansion): sau khi Bollinger Bands bị nén hoàn toàn vào bên trong Keltner Channels, năng lượng tích tụ sẽ giải phóng thành sóng mạnh một chiều.",
    context: "Tối ưu tại điểm chuyển giao từ SIDEWAYS_LOW_VOL sang HIGH_VOL (trước phiên Âu/Mỹ). Tránh giai đoạn biến động đã bung quá rộng. Hợp M15, H1, H4.",
    tools: "Bollinger Bands(16, 2.0), Keltner Channels(16, 1.5 ATR), yêu cầu tối thiểu 2 nến nén liên tiếp (min_squeeze_bars = 2) + Momentum oscillator.",
    entry: "LONG: Thoát pha nén (BB bung ra ngoài KC sau ≥ 2 nến nén) và động lượng dương tăng dần. SHORT: Thoát pha nén và động lượng âm giảm sâu hơn.",
    exitRisk: "SL đặt ở biên đối diện của vùng nén (0.45%–0.7%); TP 1.1%–1.8% hoặc thoát khi động lượng mất đà. Hủy kèo nếu pha bung không có sự mở rộng biên độ nến.",
    example: "XAUUSD M15: Nén 4 nến quanh 3640–3645, nến 14:30 bung lên đóng 3652.00 với momentum dương → Entry LONG 3652.00, SL 3635.50, TP 3692.00 → Bắt trọn pha bung sóng.",
    weaknessFilter: "Cạm bẫy: cú lừa ngược chiều (Headfake) ngay nến bung đầu tiên. Mẹo lọc: yêu cầu nến thoát nén đóng cửa đồng thuận với xu hướng EMA(36).",
  },
  atr_volume_breakout: {
    coreEdge: "Khai thác phá vỡ có dòng tiền lớn xác nhận (Institutional Breakout): nến phá vỡ đỉnh/đáy 16 phiên phải đồng thời có thân nến lớn (≥ 1×ATR) và khối lượng vượt trung bình, chứng tỏ lực đẩy thật chứ không phải nhiễu nhỏ lẻ.",
    context: "Tối ưu trong thị trường có sóng mạnh (BULL_TREND / BEAR_TREND, phiên Âu–Mỹ). Tránh thị trường thanh khoản thấp hoặc giảm/tăng li ti không có volume. Rất hợp XAUUSD M15 & H1.",
    tools: "Đỉnh/đáy 16 nến (lookback = 16), ATR(14) với min_candle_atr = 1.0, SMA Volume(20) với min_volume_ratio = 1.0.",
    entry: "LONG: Close vượt đỉnh 16 nến + thân nến xanh ≥ 1.0×ATR + Volume ≥ 1.0×TB. SHORT: Close phá đáy 16 nến + thân nến đỏ ≥ 1.0×ATR + Volume ≥ 1.0×TB.",
    exitRisk: "SL đặt theo % cố định (0.45%–0.6%) hoặc dưới đáy nến breakout; TP 0.85%–1.2% (lưu ý không đặt TP quá xa để tránh bị STRATEGY_EXIT cắt non). Hủy kèo nếu nến rút râu hơn 50% thân.",
    example: "XAUUSD M15: Phá đáy 16 nến tại 3652.04 với thân đỏ 1.25×ATR, Vol 1.4×TB → Entry SHORT 3652.04, SL 3668.47 (-0.45%), TP 3611.87 (+1.1%) → Chốt lãi gọn.",
    weaknessFilter: "Cạm bẫy: cây nến phá vỡ quá dài (> 2.5×ATR do tin sốc) khiến điểm vào bị xa và dễ bị hồi ngay sau đó. Mẹo lọc: bỏ qua các nến có thân > 2.5×ATR.",
  },
  pending_stop_breakout: {
    coreEdge: "Đón đầu pha phá vỡ cấu trúc bằng lệnh chờ Stop (Buy Stop / Sell Stop) đặt ngoài hộp giá 14 nến: chỉ khớp khi thị trường thực sự có lực đẩy xuyên qua biên cấu trúc, loại bỏ việc đoán trước hướng đi.",
    context: "Tối ưu khi thị trường tích lũy tạo hộp giá gọn trước giờ mở phiên. Tránh thị trường giật 2 đầu biên rộng. Hợp M15, H1 trên XAUUSD và FX.",
    tools: "Hộp cấu trúc 14 nến (box_period = 14) + cơ chế tự hủy lệnh chờ sau 3 nến (expire_after_bars = 3).",
    entry: "Đặt lệnh chờ BUY STOP ngay trên đỉnh hộp 14 nến và/hoặc SELL STOP ngay dưới đáy hộp 14 nến; khớp tự động khi giá xuyên qua biên.",
    exitRisk: "SL đặt theo % cố định (0.45%–0.6%) hoặc trong hộp; TP 1.1%–1.5%. Tự động hủy lệnh chờ sau 3 nến nếu giá không phá vỡ.",
    example: "XAUUSD M15: Hộp 14 nến đỉnh 3680.00 / đáy 3668.00 → Đặt SELL STOP 3667.50 (hạn 3 nến). Nến thứ 2 phá xuống khớp 3667.50, SL 3684.00, TP 3627.15.",
    weaknessFilter: "Cạm bẫy: trượt giá (slippage) khi khớp lệnh Stop đúng lúc ra tin mạnh. Mẹo lọc: chỉ giữ lệnh chờ khi biên hộp < 2.5×ATR để tránh vào khi sóng đã chạy quá xa.",
  },
  ema_rsi_pullback: {
    coreEdge: "Khai thác nhịp chốt lời ngắn hạn ngược chiều trong một xu hướng chính đang mạnh (Trend Pullback): mua ở đáy nhịp hồi trong sóng tăng và bán ở đỉnh nhịp hồi trong sóng giảm để có giá Entry tối ưu và R:R cao.",
    context: "Tối ưu nhất trong BULL_TREND và BEAR_TREND mượt (là chiến lược cân bằng nhất trên XAUUSD M15 OOS với PF 1.63). Tránh thị trường đi ngang không có xu hướng (ADX < 15).",
    tools: "EMA(12), EMA(36), RSI ngắn hạn (3 nến) để bắt cực trị nhịp hồi nhanh, ADX(14) ≥ 15.",
    entry: "LONG: EMA(12) > EMA(36) + ADX ≥ 15 + RSI(3) rơi vào vùng quá bán sâu (nhịp hồi giảm) rồi bật lên. SHORT: EMA(12) < EMA(36) + ADX ≥ 15 + RSI(3) vọt lên quá mua rồi quay đầu.",
    exitRisk: "SL chặt 0.45%–0.5% dưới đáy nhịp hồi; TP 1.0%–1.2% hoặc thoát khi xu hướng EMA gãy. Hủy kèo nếu giá đóng cửa xuyên thủng luôn EMA(36).",
    example: "XAUUSD M15: Xu hướng giảm EMA12 < EMA36, ADX = 23, giá hồi lên kéo RSI(3) > 85 tại 3665.00 → Entry SHORT 3665.00, SL 3681.50 (-0.45%), TP 3624.70 (+1.1%) → Ăn trọn sóng tiếp diễn.",
    weaknessFilter: "Cạm bẫy: nhịp hồi thực chất là khởi đầu của pha đảo chiều xu hướng lớn. Mẹo lọc: kiểm tra góc dốc EMA(36) vẫn đang hướng đúng chiều lệnh.",
  },
  limit_ema_pullback: {
    coreEdge: "Mua/bán thụ động ngay tại vùng hỗ trợ/kháng cự động EMA(12) bằng lệnh chờ Limit: tận dụng sự tôn trọng đường trung bình động của dòng tiền lớn, giảm thiểu slippage và tối đa hóa tỷ lệ R:R.",
    context: "Tối ưu trong thị trường có xu hướng đều và có các nhịp hồi chạm EMA (đứng #1 OOS trên XAUUSD M15 với +25.11%). Tránh thị trường sideway nhiễu.",
    tools: "EMA nhanh (12), EMA chậm (36), lệnh chờ Limit có thời hạn tự hủy sau 3 nến (expire_after_bars = 3).",
    entry: "LONG: Khi EMA(12) > EMA(36), đặt lệnh chờ BUY LIMIT ngay tại mức giá EMA(12). SHORT: Khi EMA(12) < EMA(36), đặt lệnh chờ SELL LIMIT tại mức EMA(12).",
    exitRisk: "SL 0.45%–0.5% phía sau EMA(36); TP 1.1%–1.5%. Tự động hủy lệnh Limit sau 3 nến nếu giá chạy luôn không quay lại đón.",
    example: "XAUUSD M15: EMA12 = 3690.00 > EMA36 = 3672.00 → Đặt BUY LIMIT 3690.00 (hạn 3 nến). Nến sau rút râu chạm 3689.50 khớp lệnh, SL 3673.40, TP 3730.60 → Chạm TP (+2.4R).",
    weaknessFilter: "Cạm bẫy: giá đâm xuyên thẳng qua cả EMA12 lẫn EMA36 khi xu hướng gãy đột ngột. Mẹo lọc: chỉ bật trong chế độ BULL_TREND / BEAR_TREND (có bộ lọc ADX của Regime Detector).",
  },
  gap_fade: {
    coreEdge: "Khai thác hiện tượng tâm lý thái quá lúc mở cửa tạo khoảng trống giá (Opening Gap): phần lớn các gap vừa phải (0.4–3.0×ATR) do mất cân bằng thanh khoản đầu phiên có xu hướng quay lại lấp gap.",
    context: "Chỉ phù hợp với tài sản có phiên đóng/mở rõ ràng (Chứng khoán, Chỉ số, Hợp đồng tương lai, mở cửa Thứ 2). KHÔNG hiệu quả trên XAUUSD M15 chạy 23/24h (quá ít lệnh).",
    tools: "ATR(14), đo khoảng trống |Open(t) - Close(t-1)| trong khoảng 0.4×ATR đến 3.0×ATR.",
    entry: "SHORT: Gap tăng mở cửa (Open > Close trước ≥ 0.4×ATR và ≤ 3.0×ATR) để đánh lấp gap xuống. LONG: Gap giảm mở cửa (Open < Close trước ≥ 0.4×ATR và ≤ 3.0×ATR) để đánh lấp gap lên.",
    exitRisk: "SL chặt trên/dưới cực trị nến mở cửa; TP tại đúng mức Close của phiên trước (lấp đủ gap). Hủy kèo nếu Gap quá lớn (> 3.0×ATR, thường là tin vĩ mô mạnh không lấp ngay).",
    example: "Mở cửa Thứ 2 XAUUSD: Thứ 6 đóng 3600.00, Thứ 2 mở gap lên 3614.00 (1.1×ATR) → Entry SHORT 3614.00, SL 3626.00, TP 3600.00 → Giá hồi lấp gap ăn +14 giá.",
    weaknessFilter: "Cạm bẫy: Gap do tin địa chính trị/vĩ mô cực mạnh sẽ chạy tiếp (Breakaway Gap) không lấp. Mẹo lọc: không dùng trên M15 vàng hàng ngày, chỉ dùng cho mở phiên đầu tuần hoặc cổ phiếu.",
  },
  gap_and_go: {
    coreEdge: "Khai thác khoảng trống phá vỡ có động lực mới (Breakaway Gap): khi tin tức lớn tạo gap ≥ 0.5×ATR và nến đầu phiên tiếp tục đẩy mạnh cùng chiều, dòng tiền mới đổ vào đẩy xu hướng đi tiếp.",
    context: "Tối ưu cho cổ phiếu mùa báo cáo tài chính, chỉ số đầu phiên Mỹ, hoặc vàng mở cửa sau tin cuối tuần cực lớn. KHÔNG hiệu quả trên XAUUSD M15 thường ngày (hầu như 0 lệnh).",
    tools: "ATR(14), điều kiện Gap ≥ 0.5×ATR (min_gap_atr = 0.5) kết hợp hướng đóng cửa nến đầu phiên.",
    entry: "LONG: Gap tăng ≥ 0.5×ATR và nến mở cửa đóng xanh tiếp diễn. SHORT: Gap giảm ≥ 0.5×ATR và nến mở cửa đóng đỏ tiếp diễn.",
    exitRisk: "SL đặt tại mức giá mở cửa hoặc lấp 50% gap; TP theo R:R ≥ 1:2. Hủy kèo nếu nến đầu tiên lập tức đảo chiều lấp hơn nửa gap.",
    example: "Chỉ số US30 mở phiên: Close hôm qua 44000, mở cửa 44250 (+0.8×ATR) và đóng nến xanh 44320 → Entry LONG 44320, SL 44180, TP 44600 (+2R).",
    weaknessFilter: "Cạm bẫy: mua ngay đỉnh hưng phấn đầu phiên rồi bị xả lấp gap. Mẹo lọc: bắt buộc có Volume đột biến gấp ≥ 1.5× trung bình ở nến mở cửa.",
  },
  vwap_ema_scalper: {
    coreEdge: "Khai thác dòng tiền định chế trong ngày xoay quanh trục giá trung bình theo khối lượng (Rolling VWAP): khi EMA cực nhanh cắt qua hướng đồng thuận với VWAP trong điều kiện biến động đủ lớn, giá thường có nhịp lướt ngắn.",
    context: "Chỉ phù hợp với tài khoản phí cực thấp (Raw/Zero Spread) trên thị trường thanh khoản cao. TRÁNH dùng trên tài khoản Cent/Standard XAUUSD M15 vì tần suất lệnh quá dày (300–500 lệnh) khiến phí + spread bào mòn sạch vốn.",
    tools: "Rolling VWAP(16), EMA(5), EMA(13), bộ lọc biên độ tối thiểu ATR% ≥ 0.03% (min_atr_pct = 0.0003).",
    entry: "LONG: Giá > VWAP(16) + EMA(5) cắt lên EMA(13) + ATR% ≥ 0.03%. SHORT: Giá < VWAP(16) + EMA(5) cắt xuống EMA(13) + ATR% ≥ 0.03%.",
    exitRisk: "SL cực gọn (0.25%–0.35%); TP nhanh (0.4%–0.6%) hoặc thoát ngay khi EMA(5) cắt ngược EMA(13). Hủy kèo khi ATR% tụt dưới ngưỡng tối thiểu.",
    example: "Tài khoản Raw Spread XAUUSD M15: Giá 3651.50 > VWAP 3646.00, EMA5 cắt lên EMA13 → Entry LONG 3651.50, SL 3640.50 (-11 giá), TP 3670.00 (+18.5 giá).",
    weaknessFilter: "Cạm bẫy: giao dịch quá mức (Overtrading) làm phí giao dịch lớn hơn cả lợi nhuận gộp. Mẹo lọc: chỉ chạy khung giờ phiên Âu/Mỹ và tăng min_atr_pct lên ≥ 0.001 để giảm số lệnh nhiễu.",
  },
  wick_rejection_scalper: {
    coreEdge: "Khai thác phản ứng từ chối giá tức thời (Price Rejection / Pinbar) quanh trục giá trị VWAP: râu nến dài chứng tỏ một phe đã đẩy giá nhưng bị phe đối diện hấp thụ hết và đẩy ngược lại.",
    context: "Tối ưu trong thị trường dao động có biên độ vừa phải quanh VWAP (BULL_LOW_VOL / SIDEWAYS). Tránh lúc tin mạnh phá một chiều không rút râu. Phù hợp M5–M15 phí thấp.",
    tools: "Rolling VWAP(16), tỷ lệ râu nến dài từ chối giá, giới hạn thời gian giữ lệnh tối đa 3 nến (max_holding_bars = 3).",
    entry: "LONG: Nến rút râu dưới dài chạm/quét qua VWAP rồi đóng cửa trên vùng hỗ trợ. SHORT: Nến rút râu trên dài từ chối vùng VWAP rồi đóng cửa phía dưới.",
    exitRisk: "SL đặt ngay ngoài đỉnh/đáy râu nến từ chối; TP cố định ngắn hoặc tự động đóng lệnh sau tối đa 3 nến (Time Stop) nếu giá không chạy đúng kỳ vọng.",
    example: "XAUUSD M15: VWAP = 3630.00, nến quét xuống 3622.00 rồi rút râu đóng xanh tại 3631.50 → Entry LONG 3631.50, SL 3620.50, TP 3648.00 (hoặc đóng sau 3 nến).",
    weaknessFilter: "Cạm bẫy: râu nến bị quét lại ngay nến kế tiếp khi xu hướng chính đang quá mạnh. Mẹo lọc: chỉ lấy tín hiệu rút râu thuận chiều với EMA(36).",
  },
};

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

    <div id="cat-modal-backdrop" style="display:none; position:fixed; inset:0; background:rgba(2,6,23,0.78); z-index:900; align-items:center; justify-content:center; padding:20px;">
      <div id="cat-modal-card" class="panel stack" style="max-width:780px; width:100%; max-height:88vh; overflow-y:auto; position:relative; border:1px solid #38BDF8; box-shadow:0 24px 60px rgba(0,0,0,0.6);"></div>
    </div>
  `;

  const gridEl = root.querySelector("#cat-grid");
  const tabsEl = root.querySelector("#cat-family-tabs");
  const searchEl = root.querySelector("#cat-search");
  const modalBackdrop = root.querySelector("#cat-modal-backdrop");
  const modalCard = root.querySelector("#cat-modal-card");

  function closeModal() {
    modalBackdrop.style.display = "none";
    modalCard.innerHTML = "";
  }

  function openStrategyModal(strat) {
    const g = STRATEGY_GUIDES[strat.name] || {
      coreEdge: strat.subtitle || "Chiến lược định lượng tích hợp trong hệ thống.",
      context: "Kiểm định trực tiếp trên Backtest Lab hoặc Walk-Forward OOS để xác định khung phù hợp.",
      tools: `${strat.parameters.length} tham số cấu hình.`,
      entry: "Theo tín hiệu Long/Short sinh bởi thuật toán chiến lược.",
      exitRisk: "Quản trị rủi ro bằng SL/TP từ EngineConfig hoặc tín hiệu thoát của chiến lược.",
      example: "Chạy trực tiếp trên Backtest Lab để xem ví dụ lệnh thực tế trên dữ liệu của bạn.",
      weaknessFilter: "Luôn bật Anti-Lookahead Audit và kiểm định qua nhiều chu kỳ Walk-Forward.",
    };

    const paramsHtml = strat.parameters.length
      ? strat.parameters
          .map(
            (p) =>
              `<span class="badge badge-muted mono" style="margin:0 4px 4px 0;">${escHtml(p.name)} = ${escHtml(String(p.default))}</span>`
          )
          .join("")
      : `<span class="dataset-meta">Không có tham số tùy chỉnh.</span>`;

    modalCard.innerHTML = `
      <div class="panel-header" style="margin-bottom:4px;">
        <div>
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <span class="badge badge-info">${escHtml(strat.family)}</span>
            <span class="badge badge-muted">${escHtml(strat.mode)}</span>
            <span class="badge badge-muted mono">Warmup: ${strat.warmup_period} nến</span>
          </div>
          <h2 class="mono" style="margin:6px 0 2px; font-size:20px;">${escHtml(strat.name)}</h2>
          <div class="dataset-meta">${escHtml(strat.subtitle)}</div>
        </div>
        <button type="button" id="cat-modal-close" class="icon-btn" aria-label="Đóng">
          <i data-lucide="x"></i>
        </button>
      </div>

      <div style="padding:10px 12px; border-radius:8px; background:rgba(30,41,59,0.55); border:1px solid var(--color-border);">
        <div class="label-xs" style="margin-bottom:6px;">MINH HỌA BIỂU ĐỒ &amp; ĐIỂM VÀO / SL / TP</div>
        ${renderStrategyDiagram(strat.name)}
      </div>

      <div style="padding:10px 12px; border-radius:8px; background:rgba(30,41,59,0.55); border:1px solid var(--color-border);">
        <div class="label-xs" style="margin-bottom:6px;">THAM SỐ MẶC ĐỊNH</div>
        <div>${paramsHtml}</div>
      </div>

      <div class="stack" style="gap:10px; font-size:13.5px; line-height:1.6;">
        <div><strong>1. Tư tưởng cốt lõi (Core Edge):</strong> ${escHtml(g.coreEdge)}</div>
        <div><strong>2. Bối cảnh &amp; Khung thời gian:</strong> ${escHtml(g.context)}</div>
        <div><strong>3. Công cụ &amp; Chỉ báo:</strong> ${escHtml(g.tools)}</div>
        <div><strong>4. Quy tắc vào lệnh (Entry):</strong> ${escHtml(g.entry)}</div>
        <div><strong>5. Thoát lệnh &amp; Quản trị rủi ro:</strong> ${escHtml(g.exitRisk)}</div>
        <div style="padding:10px 12px; border-radius:8px; background:rgba(34,197,94,0.10); border-left:3px solid #22C55E;">
          <strong>6. Ví dụ thực tế:</strong> ${escHtml(g.example)}
        </div>
        <div style="padding:10px 12px; border-radius:8px; background:rgba(245,158,11,0.10); border-left:3px solid #F59E0B;">
          <strong>7. Điểm yếu &amp; Bộ lọc tối ưu:</strong> ${escHtml(g.weaknessFilter)}
        </div>
      </div>

      <div class="row" style="justify-content:flex-end; gap:8px; margin-top:6px;">
        <button type="button" id="cat-modal-close-2" class="btn btn-secondary btn-sm">Đóng</button>
        <button type="button" id="cat-modal-open-lab" class="btn btn-primary btn-sm">
          <i data-lucide="play"></i>
          <span>Mở trong Backtest Lab</span>
        </button>
      </div>
    `;

    modalBackdrop.style.display = "flex";
    modalCard.querySelector("#cat-modal-close").addEventListener("click", closeModal);
    modalCard.querySelector("#cat-modal-close-2").addEventListener("click", closeModal);
    modalCard.querySelector("#cat-modal-open-lab").addEventListener("click", () => {
      closeModal();
      ctx.state.selectedStrategy = strat.name;
      ctx.navigate("lab");
    });
    renderIcons();
  }

  function draw() {
    const q = query.trim().toLowerCase();
    const list = ctx.state.strategies.filter((s) => {
      const famOk = activeFam === "ALL" || s.family === activeFam;
      const qOk =
        !q ||
        s.name.toLowerCase().includes(q) ||
        s.subtitle.toLowerCase().includes(q) ||
        s.family.toLowerCase().includes(q);
      return famOk && qOk;
    });

    if (!list.length) {
      gridEl.innerHTML = `<div class="panel empty-state" style="grid-column:1/-1;">Không tìm thấy chiến lược phù hợp.</div>`;
      return;
    }

    gridEl.innerHTML = list
      .map(
        (s) => `
      <article class="strategy-card" data-card-strat="${escHtml(s.name)}" style="cursor:pointer;">
        <div class="row" style="justify-content:space-between;">
          <span class="badge badge-info">${escHtml(s.family)}</span>
          <span class="badge badge-muted">${escHtml(s.mode)}</span>
        </div>
        <div>
          <h3 class="mono" style="margin:0; font-size:15px;">${escHtml(s.name)}</h3>
          <p style="margin:4px 0 0; font-size:12.5px; color:var(--color-muted-foreground);">${escHtml(s.subtitle)}</p>
        </div>
        <div style="border-radius:8px; overflow:hidden; margin:2px 0;">
          ${renderStrategyDiagram(s.name)}
        </div>
        <div class="row" style="font-size:11.5px; color:var(--color-muted-foreground);">
          <span class="mono">Warmup: ${s.warmup_period} nến</span>
          <span>·</span>
          <span class="mono">${s.parameters.length} tham số</span>
        </div>
        <div class="grid-2" style="gap:6px;">
          <button type="button" class="btn btn-secondary btn-sm btn-full" data-info-strat="${escHtml(s.name)}">
            <i data-lucide="book-open"></i>
            <span>Giải thích</span>
          </button>
          <button type="button" class="btn btn-primary btn-sm btn-full" data-open-strat="${escHtml(s.name)}">
            <i data-lucide="arrow-right"></i>
            <span>Backtest</span>
          </button>
        </div>
      </article>
    `
      )
      .join("");

    for (const card of gridEl.querySelectorAll("[data-card-strat]")) {
      card.addEventListener("click", (e) => {
        if (e.target.closest("[data-open-strat]")) return;
        const strat = ctx.state.strategies.find((x) => x.name === card.dataset.cardStrat);
        if (strat) openStrategyModal(strat);
      });
    }
    for (const btn of gridEl.querySelectorAll("[data-open-strat]")) {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        ctx.state.selectedStrategy = btn.dataset.openStrat;
        ctx.navigate("lab");
      });
    }
    renderIcons();
  }

  const onKeyDown = (e) => {
    if (e.key === "Escape" && modalBackdrop.style.display === "flex") closeModal();
  };
  document.addEventListener("keydown", onKeyDown);
  modalBackdrop.addEventListener("click", (e) => {
    if (e.target === modalBackdrop) closeModal();
  });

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
  return () => {
    document.removeEventListener("keydown", onKeyDown);
  };
}
