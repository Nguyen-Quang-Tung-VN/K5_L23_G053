# 07 — Nhật ký thí nghiệm

> Ghi mỗi lần chạy. Số liệu chính lấy từ `runs/results.csv` (slice `all` và `test_hard`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ | mAP | mAP50 | mAP test_hard | mAP night | AP rider | AP motor | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 09/12/2026 | 0 | baseline | yolo26s.pt | 10000 | – | 25.19 | 46.12 | 24.92 | 22.64 | 16.72 | 16.40 | 3.40 h | Hưng | T4 batch=16, 60 epochs |
| | 1 | E0_continue | baseline | 0 | 4000 | | | | | | | | | đối chứng, không thể thắng |
| | 1 | E1_random | baseline | 4000 | 0 | | | | | | | | | |
| 10/12/2026 | 1 | E2_hard100 | baseline | 4000 | 0 | 27.02 | 48.75 | 26.87 | 24.81 | 19.42 | 19.96 | 0.97 h | Thế Anh | RTX 2000 Ada batch=16, 40 epochs (best ep 32) |
| | 1 | E3_mix70 | baseline | 2800 | 1200 | | | | | | | | | |
| | 1 | E4_mix50 | baseline | 2000 | 2000 | | | | | | | | | |
| | 1 | E5_uncertainty | baseline | 2800 | 1200 | | | | | | | | | chọn không cần nhãn |
| | 2 | (winner) | round_1 winner | | | | | | | | | | | |

## Quyết định
| Ngày | Quyết định | Lý do / số liệu |
|---|---|---|
| 09/12/2026 | Top-3 edge case = (1) Vật nhỏ (`size=small`), (2) Vật bị che khuất (`occluded=True`), (3) Ban đêm (`night`) + xe 2 bánh (`motorcycle`/`rider`/`bicycle`) | `edge_case_impact.csv` |
| | Tỷ lệ nhãn nhiễu top-200 = | `review_sheet.csv` |
| | Cấu hình thắng vòng 1 = | `round_1/winner.json` |
| | Winner hơn E1_random có ý nghĩa? Δ = … [CI …] | `round_1/significance/bootstrap_ci.md` |
| 09/12/2026 | Spearman(unc_score, hard_score) = `0.7413` (trên 20.000 ảnh `D_pool`) | `round_1/mining/mining_summary.json` |

## Thay đổi config
| Ngày | Khoá | Cũ → Mới | Lý do |
|---|---|---|---|
| 2026-12-09 | `mining.class_weight_cap` | (không có) → `rare` | Trên D_base thật, class `train` (25 box) có w = 5,21 = 63× `car`, chiếm 52% tổng trọng số; một dự đoán `train` báo nhầm lấn át cả `hard_score` lẫn `unc_score`. Cap bằng class hiếm nặng nhất (`motorcycle`) → `train` ≈ 16× `car`; thứ hạng giữa 9 class còn lại không đổi (P3) |
| 2026-12-09 | `finetune.epochs` / `patience` | `20` → `40` / `10` → `15` | Tăng số epoch fine-tune lên 40 (và `patience=15`) để mô hình hội tụ đủ trước khi đánh giá Vòng 1 |

## Ghi chú Vòng 1 (Mining & Selection)
- **Tương quan `unc_score` vs `hard_score`:** `spearman_unc_vs_hard = 0.7413` trên 20.000 ảnh `D_pool` — cho thấy chọn ảnh không cần nhãn (`E5_uncertainty`) bám khá sát độ khó thật.
- **So sánh `E3_mix70_new` (2.800 ảnh khó) vs `D_pool` (20.000 ảnh)** (`selection_summary.csv`):
  - `has_rare`: `67.07%` vs `20.69%` (+3.2×; gom được `1.070/1.315` box `rider`, `641/841` box `motorcycle`, `1.594/2.024` box `bicycle`).
  - `mean_n_small`: `16.36` vs `10.10` (+62%).
  - `timeofday=night`: `25.39%` vs `40.03%` (thấp hơn pool vì xe 2 bánh hiếm và cảnh nhiều vật nhỏ xuất hiện nhiều hơn vào ban ngày — điểm cần lưu ý khi phân tích).
