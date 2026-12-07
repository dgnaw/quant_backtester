# Báo Cáo Tuần Đánh Giá Regime: `sqlite:XAUUSD_M15` (2026-W49)

- **Mã báo cáo:** `weekly_regime_XAUUSD_M15_2026-W49`
- **Cửa sổ đánh giá:** `2026-11-26T14:15:00+00:00` → `2026-12-03T14:15:00+00:00` (442 nến, warm-up đệm: 250 nến)
- **Tổng Return tuần:** `-1.13%` | **Profit Factor:** `0.32` | **Win Rate:** `21.4%` | **Max DD:** `-1.30%` | **Số lệnh:** `14`

## 1. Cờ Chẩn Đoán Tự Động (AI Diagnostic Flags)
- Không phát hiện bất thường nghiêm trọng trong tuần này (`HEALTHY`).

## 2. Đối Chiếu Kỳ Vọng Train (IS) vs Thực Tế Tuần (Forward OOS)
| Chỉ số | Kỳ vọng IS (trung bình chế độ hoạt động) | Thực tế tuần (OOS) | Ghi chú |
| :--- | :---: | :---: | :--- |
| Return % | `+1.60%` | `-1.13%` | Chênh lệch: `-2.73%` |
| Profit Factor | `1.88` | `0.32` | Số chế độ active trong map: `3/3` |

## 3. Phân Rã Theo Chế Độ Thị Trường & Kiểm Toán Cổng CASH
| Chế độ | Thời gian (%) | Chiến lược trong Policy | Số lệnh | Return (%) | Net PnL ($) | PF |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `BEAR_TREND` | 12.2% (54) | `atr_volume_breakout` | 4 | -0.74% | -59.66 | 0.00 |
| `BULL_TREND` | 28.3% (125) | `atr_volume_breakout` | 4 | -0.15% | +5.50 | 1.21 |
| `SIDEWAYS_RANGE` | 59.5% (263) | `rsi_bollinger_range` | 6 | -0.25% | -59.12 | 0.27 |

- **Kiểm toán Cổng CASH:** Đứng ngoài `0/442` nến (**0.0%** thời gian), biên độ giá trong vùng CASH: `+0.00%`.

## 4. Đối Chiếu 15 Chiến Lược Trong Tuần (Counterfactual Leaderboard — Top 7)
| Hạng | Chiến lược | Họ | Return tuần (%) | PF | Max DD (%) | Số lệnh |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| #1 | `atr_volume_breakout` | `BREAKOUT` | +0.75% | 1.58 | -1.15% | 14 |
| #2 | `macd_momentum` | `MOMENTUM` | +0.61% | 1.36 | -1.08% | 31 |
| #3 | `gap_fade` | `GAP` | -0.25% | 0.00 | -0.25% | 1 |
| #4 | `ema_trend` | `TREND` | -0.31% | 0.47 | -0.61% | 4 |
| #5 | `ema_rsi_pullback` | `PULLBACK` | -0.33% | 0.52 | -0.48% | 10 |
| #6 | `vwap_ema_scalper` | `SCALPING` | -0.43% | 0.91 | -1.46% | 86 |
| #7 | `rsi_bollinger_range` | `RANGE` | -0.97% | 0.29 | -0.97% | 11 |

### Cơ hội bỏ lỡ theo chế độ (Missed Opportunities)
| Chế độ | Policy hiện tại (Return %) | Ứng viên tốt nhất tuần này (Return %) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `BEAR_TREND` | `atr_volume_breakout` (-0.74%) | `gap_fade` (+0.00%) | **+0.74%** |

## 5. Sức Khỏe Detector & Lý Do Đóng Lệnh (SL / TP)
- **Detector:** `27` lần đổi chế độ, trung bình `15.79` nến/đoạn, tỷ lệ nhiễu ngắn (≤ 3 nến): **`21.4%`**.
- **Đóng lệnh:** `14` lệnh | Dính `STOP_LOSS`: **57.1%** | Chạm `TAKE_PROFIT`: **0.0%**.

| Lý do đóng | Số lệnh | Tỷ trọng (%) | Tổng PnL ($) | PnL TB / lệnh ($) |
| :--- | :---: | :---: | :---: | :---: |
| `STOP_LOSS` | 8 | 57.1% | -143.34 | -17.92 |
| `STRATEGY_EXIT` | 5 | 35.7% | +20.85 | +4.17 |
| `END_OF_TEST` | 1 | 7.1% | +9.21 | +9.21 |

---
*Ghi chú chống Overfitting: Chỉ tinh chỉnh tham số Engine/Trainer khi cùng một cờ chẩn đoán lặp lại trong 3–4 tuần liên tiếp, và luôn xác minh lại qua Walk-Forward OOS.*
