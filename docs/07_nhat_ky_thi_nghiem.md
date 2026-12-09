# 07 — Nhật ký thí nghiệm

> Ghi mỗi lần chạy. Số liệu chính lấy từ `runs/results.csv` (slice `all` và `test_hard`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ | mAP | mAP50 | mAP test_hard | mAP night | AP rider | AP motor | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 09/12/2026 | 0 | baseline | yolo26s.pt | 10000 | – | 25.19 | 46.12 | 24.92 | 22.64 | 16.72 | 16.40 | 3.40 h | Hưng | T4 batch=16, 60 epochs |
| 10/12/2026 | 1 | E0_continue | baseline | 0 | 4000 | 25.05 | 46.00 | 24.82 | 22.57 | 16.44 | 16.08 | 0.70 h | Học | đối chứng, không thể thắng; RTX 2060 SUPER batch=16, 40 epochs (early stop ep 16, best ep 1) |
| | 1 | E1_random | baseline | 4000 | 0 | | | | | | | | | |
| | 1 | E2_hard100 | baseline | 4000 | 0 | | | | | | | | | |
| | 1 | E3_mix70 | baseline | 2800 | 1200 | | | | | | | | | |
| | 1 | E4_mix50 | baseline | 2000 | 2000 | | | | | | | | | |
| | 1 | E5_uncertainty | baseline | 2800 | 1200 | | | | | | | | | chọn không cần nhãn |
| | 2 | (winner) | round_1 winner | | | | | | | | | | | |

## Quyết định
| Ngày | Quyết định | Lý do / số liệu |
|---|---|---|
| | Top-3 edge case = | `edge_case_impact.csv` |
| 10/12/2026 | Tỷ lệ nhãn nhiễu top-200 = `55.5%` (`111/200` ảnh lỗi nhãn GT: `50` thiếu nhãn, `41` lỗi/gộp/lệch box, `20` sai class) | `round_1/mining/review/review_sheet.csv` |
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
- **Đối chiếu các tập chọn `E0`–`E5` khác** (`selection_summary.csv`, P1 xác nhận): `E0_continue_new` = `0` ảnh mới (100% replay `4.000` ảnh dễ `D_base`); `E1_random_new` bám phân phối gốc (`has_rare=21.17%`, `night=39.87%`, `mean_n_small=10.10`); tỷ lệ `has_rare` tăng dần khi cô đặc top-hard (`E2_hard100`: `58.40%` → `E3_mix70`: `67.07%` → `E4_mix50`: `73.85%`); `E5_uncertainty_new` đạt `has_rare=57.71%` và `mean_n_small=16.78` dù không dùng nhãn GT.
- **Kiểm tra trực quan Top-200 ảnh điểm khó cao nhất** (`round_1/mining/review/review_sheet.csv`, P1 chấm mắt 200/200 ảnh):
  - **Tỷ lệ nhãn nhiễu BDD100K = `55.5%` (`111/200` ảnh có `label_issue=y`; `89/200` = `44.5%` là ca khó thật do mô hình)**; phân theo bậc hạng: Top-50 = `54.0%` (`27/50`), Top-100 = `58.0%` (`58/100`).
  - **Cơ cấu 111 ảnh nhiễu nhãn:** `50` ảnh (`25.0%`) thiếu box GT thật (người đi bộ, xe đạp, ô tô, xe tải, biển cấm đỗ, đèn tín hiệu) làm dự đoán đúng bị phạt `fp_bg`; `41` ảnh (`20.5%`) lỗi khung bao (gộp nhiều vật vào 1 box rộng, cắt cụt chỉ khoanh chấm đèn/nóc xe làm trượt `IoU < 0.50`, hoặc vẽ trùng box); `20` ảnh (`10.0%`) gán sai class (hành khách trên xe buýt 2 tầng mui trần gán `rider`, đám đông người đi bộ gán `car`, xe tải/xe buýt lớn gán `car`, mô tô gán `bicycle`, bóng phản chiếu kính gán `car`). Kết quả giải thích vì sao cần pha ảnh dễ (`E3`/`E4`) và lọc nhiễu ở Vòng 2.
