# Báo Cáo Tuần Đánh Giá Regime: `synthetic_multi_regime_360` (2025-W03)

- **Mã báo cáo:** `weekly_regime_synthetic_multi_regime_360_2025-W03`
- **Cửa sổ đánh giá:** `2025-01-10T23:00:00+00:00` → `2025-01-15T23:00:00+00:00` (121 nến, warm-up đệm: 80 nến)
- **Tổng Return tuần:** `-0.02%` | **Profit Factor:** `0.91` | **Win Rate:** `22.2%` | **Max DD:** `-0.27%` | **Số lệnh:** `9`

## 1. Cờ Chẩn Đoán Tự Động (AI Diagnostic Flags)
- Không phát hiện bất thường nghiêm trọng trong tuần này (`HEALTHY`).

## 2. Đối Chiếu Kỳ Vọng Train (IS) vs Thực Tế Tuần (Forward OOS)
| Chỉ số | Kỳ vọng IS (trung bình chế độ hoạt động) | Thực tế tuần (OOS) | Ghi chú |
| :--- | :---: | :---: | :--- |
| Return % | `+0.50%` | `-0.02%` | Chênh lệch: `-0.52%` |
| Profit Factor | `0.00` | `0.91` | Số chế độ active trong map: `3/3` |

## 3. Phân Rã Theo Chế Độ Thị Trường & Kiểm Toán Cổng CASH
| Chế độ | Thời gian (%) | Chiến lược trong Policy | Số lệnh | Return (%) | Net PnL ($) | PF |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `BEAR_TREND` | 1.6% (2) | `atr_volume_breakout` | 0 | -0.07% | +0.00 | 0.00 |
| `BULL_TREND` | 57.9% (70) | `ema_trend` | 1 | +0.02% | +11.55 | 0.00 |
| `SIDEWAYS_RANGE` | 40.5% (49) | `vwap_ema_scalper` | 8 | +0.02% | -13.80 | 0.44 |

- **Kiểm toán Cổng CASH:** Đứng ngoài `0/121` nến (**0.0%** thời gian), biên độ giá trong vùng CASH: `+0.00%`.

## 4. Đối Chiếu 15 Chiến Lược Trong Tuần (Counterfactual Leaderboard — Top 7)
| Hạng | Chiến lược | Họ | Return tuần (%) | PF | Max DD (%) | Số lệnh |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| #1 | `atr_volume_breakout` | `BREAKOUT` | +0.84% | 0.00 | -0.07% | 1 |
| #2 | `macd_momentum` | `MOMENTUM` | +0.71% | 6.59 | -0.10% | 3 |
| #3 | `vwap_ema_scalper` | `SCALPING` | +0.44% | 2.09 | -0.37% | 19 |
| #4 | `ema_rsi_pullback` | `PULLBACK` | +0.11% | 3.78 | -0.04% | 5 |
| #5 | `ema_trend` | `TREND` | +0.00% | 0.00 | 0.00% | 0 |
| #6 | `rsi_bollinger_range` | `RANGE` | +0.00% | 0.00 | 0.00% | 0 |
| #7 | `gap_fade` | `GAP` | +0.00% | 0.00 | 0.00% | 0 |

### Cơ hội bỏ lỡ theo chế độ (Missed Opportunities)
| Chế độ | Policy hiện tại (Return %) | Ứng viên tốt nhất tuần này (Return %) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `BULL_TREND` | `ema_trend` (+0.02%) | `atr_volume_breakout` (+0.89%) | **+0.87%** |

## 5. Sức Khỏe Detector & Lý Do Đóng Lệnh (SL / TP)
- **Detector:** `9` lần đổi chế độ, trung bình `12.1` nến/đoạn, tỷ lệ nhiễu ngắn (≤ 3 nến): **`30.0%`**.
- **Đóng lệnh:** `9` lệnh | Dính `STOP_LOSS`: **11.1%** | Chạm `TAKE_PROFIT`: **22.2%**.

| Lý do đóng | Số lệnh | Tỷ trọng (%) | Tổng PnL ($) | PnL TB / lệnh ($) |
| :--- | :---: | :---: | :---: | :---: |
| `STRATEGY_EXIT` | 5 | 55.6% | -13.80 | -2.76 |
| `TAKE_PROFIT` | 2 | 22.2% | +22.24 | +11.12 |
| `END_OF_TEST` | 1 | 11.1% | -3.90 | -3.90 |
| `STOP_LOSS` | 1 | 11.1% | -6.79 | -6.79 |

---
*Ghi chú chống Overfitting: Chỉ tinh chỉnh tham số Engine/Trainer khi cùng một cờ chẩn đoán lặp lại trong 3–4 tuần liên tiếp, và luôn xác minh lại qua Walk-Forward OOS.*
