# Báo Cáo Tuần Đánh Giá Regime: `sqlite:XAUUSD_M15` (2026-W51)

- **Mã báo cáo:** `weekly_regime_XAUUSD_M15_2026-W51`
- **Cửa sổ đánh giá:** `2026-12-07T02:15:00+00:00` → `2026-12-14T02:15:00+00:00` (461 nến, warm-up đệm: 250 nến)
- **Tổng Return tuần:** `+1.01%` | **Profit Factor:** `4.89` | **Win Rate:** `66.7%` | **Max DD:** `-0.17%` | **Số lệnh:** `9`

## 1. Cờ Chẩn Đoán Tự Động (AI Diagnostic Flags)
- Không phát hiện bất thường nghiêm trọng trong tuần này (`HEALTHY`).

## 2. Đối Chiếu Kỳ Vọng Train (IS) vs Thực Tế Tuần (Forward OOS)
| Chỉ số | Kỳ vọng IS (trung bình chế độ hoạt động) | Thực tế tuần (OOS) | Ghi chú |
| :--- | :---: | :---: | :--- |
| Return % | `+0.99%` | `+1.01%` | Chênh lệch: `+0.02%` |
| Profit Factor | `1.64` | `4.89` | Số chế độ active trong map: `3/3` |

## 3. Phân Rã Theo Chế Độ Thị Trường & Kiểm Toán Cổng CASH
| Chế độ | Thời gian (%) | Chiến lược trong Policy | Số lệnh | Return (%) | Net PnL ($) | PF |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `BEAR_TREND` | 12.8% (59) | `limit_ema_pullback` | 3 | +0.15% | +14.96 | 2.65 |
| `BULL_TREND` | 7.6% (35) | `rsi_bollinger_range` | 3 | +0.18% | +21.94 | 2.30 |
| `SIDEWAYS_RANGE` | 79.6% (367) | `rsi_bollinger_range` | 3 | +0.68% | +64.11 | 0.00 |

- **Kiểm toán Cổng CASH:** Đứng ngoài `0/461` nến (**0.0%** thời gian), biên độ giá trong vùng CASH: `+0.00%`.

## 4. Đối Chiếu 15 Chiến Lược Trong Tuần (Counterfactual Leaderboard — Top 7)
| Hạng | Chiến lược | Họ | Return tuần (%) | PF | Max DD (%) | Số lệnh |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| #1 | `rsi_bollinger_range` | `RANGE` | +0.86% | 6.06 | -0.17% | 5 |
| #2 | `ema_rsi_pullback` | `PULLBACK` | -0.49% | 0.17 | -0.49% | 8 |
| #3 | `pending_stop_breakout` | `BREAKOUT` | -0.80% | 0.72 | -1.54% | 29 |
| #4 | `limit_ema_pullback` | `PULLBACK` | -0.86% | 0.36 | -0.89% | 22 |
| #5 | `ema_trend` | `TREND` | -1.62% | 0.00 | -1.73% | 9 |
| #6 | `macd_momentum` | `MOMENTUM` | -1.75% | 0.51 | -3.00% | 41 |
| #7 | `atr_volume_breakout` | `BREAKOUT` | -2.13% | 0.27 | -2.39% | 17 |

## 5. Sức Khỏe Detector & Lý Do Đóng Lệnh (SL / TP)
- **Detector:** `12` lần đổi chế độ, trung bình `35.46` nến/đoạn, tỷ lệ nhiễu ngắn (≤ 3 nến): **`0.0%`**.
- **Đóng lệnh:** `9` lệnh | Dính `STOP_LOSS`: **11.1%** | Chạm `TAKE_PROFIT`: **22.2%**.

| Lý do đóng | Số lệnh | Tỷ trọng (%) | Tổng PnL ($) | PnL TB / lệnh ($) |
| :--- | :---: | :---: | :---: | :---: |
| `STRATEGY_EXIT` | 6 | 66.7% | +53.68 | +8.95 |
| `TAKE_PROFIT` | 2 | 22.2% | +64.23 | +32.12 |
| `STOP_LOSS` | 1 | 11.1% | -16.90 | -16.90 |

---
*Ghi chú chống Overfitting: Chỉ tinh chỉnh tham số Engine/Trainer khi cùng một cờ chẩn đoán lặp lại trong 3–4 tuần liên tiếp, và luôn xác minh lại qua Walk-Forward OOS.*
