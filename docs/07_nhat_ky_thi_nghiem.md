# 07 — Nhật ký thí nghiệm

> Ghi mỗi lần chạy. Số liệu chính lấy từ `runs/results.csv` (slice `all` và `test_hard`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ | mAP | mAP50 | mAP test_hard | mAP night | AP rider | AP motor | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 09/12/2026 | 0 | baseline | yolo26s.pt | 10000 | – | 25.19 | 46.12 | 24.92 | 22.64 | 16.72 | 16.40 | 3.40 h | Hưng | T4 batch=16, 60 epochs |
| 10/12/2026 | 1 | E0_continue | baseline | 0 | 4000 | 25.05 | 46.00 | 24.82 | 22.57 | 16.44 | 16.08 | 0.70 h | Học | đối chứng, không thể thắng; 40 epochs |
| 10/12/2026 | 1 | E1_random | baseline | 4000 | 0 | 26.16 | 47.44 | 25.95 | 23.93 | 17.72 | 18.67 | | Hưng | 40 epochs, chọn ngẫu nhiên 4.000 ảnh |
| 10/12/2026 | 1 | E2_hard100 | baseline | 4000 | 0 | 27.02 | 48.75 | 26.87 | 24.81 | 19.42 | 19.96 | 0.97 h | Thế Anh | Winner Vòng 1 (40 epochs, dẫn đầu 9/9 slice) |
| 10/12/2026 | 1 | E3_mix70 | baseline | 2800 | 1200 | 26.88 | 48.57 | 26.73 | 24.40 | 19.82 | 19.98 | | Tùng | 40 epochs (tăng +0.25% so với bản chạy thử 20ep) |
| 10/12/2026 | 1 | E4_mix50 | baseline | 2000 | 2000 | 26.54 | 48.16 | 26.39 | 24.19 | 19.92 | 19.74 | | A Tuấn | 40 epochs (Kaggle/Colab) |
| 10/12/2026 | 1 | E5_uncertainty | baseline | 2800 | 1200 | 26.66 | 48.15 | 26.50 | 24.23 | 19.68 | 19.32 | | Tùng | chọn không cần nhãn (label-free), 40 epochs |
| 10/12/2026 | 2 | E2_hard100 | R1 E2_hard100 | 4000 | 0 | 26.14 | 47.39 | 25.88 | 24.11 | 17.32 | 17.53 | 1.35 h | Học | Vòng 2 Cách A (công thức gốc, 16k pool còn lại, RTX 2060 SUPER) — HOLD Release Gate |
| 10/12/2026 | 2 | E2_r2_clean_strat | R1 E2_hard100 | 4000 | 0 | 26.34 | 47.76 | 26.28 | 24.24 | 18.07 | 18.13 | 1.35 h | Học | Winner Vòng 2 Cách B (lọc fp_bg ≥ 0.55 + quota rare/rain/night; > Cách A +0.20 all / +0.40 hard, p≤0.01) — HOLD vs R1 |

## Quyết định
| Ngày | Quyết định | Lý do / số liệu |
|---|---|---|
| 09/12/2026 | Top-3 edge case = (1) Vật nhỏ (`size=small`), (2) Vật bị che khuất (`occluded=True`), (3) Ban đêm (`night`) + xe 2 bánh (`motorcycle`/`rider`/`bicycle`) | `edge_case_impact.csv` |
| 10/12/2026 | Tỷ lệ nhãn nhiễu top-200 = `55.5%` (`111/200` ảnh lỗi nhãn GT: `50` thiếu nhãn, `41` lỗi/gộp/lệch box, `20` sai class) | `round_1/mining/review/review_sheet.csv` |
| 10/12/2026 | Cấu hình thắng vòng 1 = `E2_hard100` (`mAP = 27.02%`, `+1.83%` vs baseline, dẫn đầu cả 9/9 slice) | `round_1/winner.json` |
| 10/12/2026 | Winner hơn E1_random có ý nghĩa? Có (`p = 0.000`): `all` Δ = `+0.86` `[+0.68, +1.09]`; `test_hard` Δ = `+0.92` `[+0.73, +1.15]` | `round_1/significance/bootstrap_ci.md` |
| 09/12/2026 | Spearman(unc_score, hard_score) = `0.7413` (trên 20.000 ảnh `D_pool`) | `round_1/mining/mining_summary.json` |
| 10/12/2026 | Bổ sung lát cắt độc lập `test_normal` (`~test_hard`, 3.799 ảnh) làm Regression Suite kiểm chứng Stability | `R1 E2_hard100` đạt `30.25%` (`+1.16%` vs Baseline `29.09%`), không quên cảnh thường |
| 10/12/2026 | Vòng 2 (RQ3 & Cách A vs B): `E2_r2_clean_strat` thắng `E2_hard100` R2 (`+0.20%` all / `+0.40%` test_hard, `p ≤ 0.01`), nhưng cả 2 giảm so với R1 Champion (`-0.69%` / `-0.88%`) | `round_2/significance/bootstrap_ci.md` — **MLOps Release Gate: HOLD Vòng 2, DEPLOY `R1 E2_hard100` (`27.02%`)** |

## Thay đổi config
| Ngày | Khoá | Cũ → Mới | Lý do |
|---|---|---|---|
| 2026-12-09 | `mining.class_weight_cap` | (không có) → `rare` | Trên D_base thật, class `train` (25 box) có w = 5,21 = 63× `car`, chiếm 52% tổng trọng số; một dự đoán `train` báo nhầm lấn át cả `hard_score` lẫn `unc_score`. Cap bằng class hiếm nặng nhất (`motorcycle`) → `train` ≈ 16× `car`; thứ hạng giữa 9 class còn lại không đổi (P3) |
| 2026-12-09 | `finetune.epochs` / `patience` | `20` → `40` / `10` → `15` | Tăng số epoch fine-tune lên 40 (và `patience=15`) để mô hình hội tụ đủ trước khi đánh giá Vòng 1 |
| 2026-12-10 | `mining.fp_noise_conf`, `fp_weight_clean`, `fp_cap` & `E2_r2_clean_strat` | (nhánh `develop`) → `0.55 / 0.25 / 0.50` + `stratified_quotas: {has_rare: 0.30, rain_snow: 0.22, night: 0.38}` | Thử nghiệm đối chứng Cách B (chuẩn Workshop 09 Slide 13 + Workshop 10 Slide 21/23) chống bẫy nhãn nhiễu `fp_bg` và giữ quota lát cắt yếu ở Vòng 2 |
| 2026-12-10 | `all_slices` & `significance.slices` | thêm `test_normal` (`~test_hard`) | Bổ sung Regression Suite độc lập (3.799 ảnh) trong `D_test` để đo Stability và vận hành MLOps Release Gate 3 cửa |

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

## Kết quả kiểm định Bootstrap 95% CI (Vòng 1, 500 resamples)
- `E2_hard100` vs `baseline`: `all` Δ = `+1.83` `[+1.61, +2.12]` (`p = 0.000` ✔), `test_hard` Δ = `+1.95` `[+1.70, +2.27]` (`p = 0.000` ✔)
- `E2_hard100` vs `E1_random`: `all` Δ = `+0.86` `[+0.68, +1.09]` (`p = 0.000` ✔), `test_hard` Δ = `+0.92` `[+0.73, +1.15]` (`p = 0.000` ✔)
- `E3_mix70` vs `E1_random`: `all` Δ = `+0.72` `[+0.50, +0.91]` (`p = 0.000` ✔), `test_hard` Δ = `+0.78` `[+0.56, +1.00]` (`p = 0.000` ✔)
- `E5_uncertainty` (label-free) vs `E1_random`: `all` Δ = `+0.50` `[+0.30, +0.70]` (`p = 0.000` ✔), `test_hard` Δ = `+0.55` `[+0.33, +0.75]` (`p = 0.000` ✔)
- `E4_mix50` vs `E1_random`: `all` Δ = `+0.38` `[+0.16, +0.59]` (`p = 0.000` ✔), `test_hard` Δ = `+0.44` `[+0.22, +0.64]` (`p = 0.000` ✔)
- `E0_continue` vs `baseline`: `all` Δ = `-0.14` `[-0.22, -0.03]` (`p = 1.000` ✔ — xác nhận train thêm epoch trên dữ liệu cũ không cải thiện mà giảm nhẹ do overfit).

## Kết quả Vòng 2 (M4 · Cách A vs Cách B), Chẩn đoán Workshop 09/10 & ONNX Benchmark (nhánh `develop`)
- **Mining Vòng 2 trên 16.000 ảnh `D_pool` còn lại** (`0` ảnh trùng Vòng 1; `spearman_unc_vs_hard = 0.6333`):
  - `E2_hard100` (Cách A): `night = 40.50%`, `has_rare = 21.95%`, `1.214` box `fp_bg (conf ≥ 0.55)`.
  - `E2_r2_clean_strat` (Cách B): `night = 55.70%` (`+15.2%`), `has_rare = 30.05%` (`+8.1%`), **giảm 32.1% bẫy `fp_bg` nhiễu** (`1.214 → 824`), khác biệt **1.286/4.000 ảnh (`32.2%`)** so với Cách A.
- **Paired Bootstrap 95% CI Vòng 2 (500 resamples trên `all`, `test_hard`, `test_normal`):**
  - `E2_r2_clean_strat` vs `E2_hard100` (R2): `all` Δ = `+0.20` `[+0.03, +0.37]` (`p = 0.010` ✔); `test_hard` Δ = `+0.40` `[+0.21, +0.60]` (`p = 0.000` ✔); `test_normal` Δ = `-0.31` `[-0.49, -0.11]` (`p = 0.996` ✔ — minh chứng thực nghiệm rõ nét đánh đổi *Plasticity vs. Stability* khi ép quota `night/rare` mà không replay `D_base`).
  - `E2_r2_clean_strat` vs `R1_E2_hard100`: `all` Δ = `-0.69` `[-0.91, -0.51]` (`p = 1.000` ✔); `E2_hard100` (R2) vs `R1_E2_hard100`: `all` Δ = `-0.88` `[-1.11, -0.69]` (`p = 1.000` ✔).
  - **Kết luận RQ3 & MLOps Release Gate:** Fine-tune nối tiếp Vòng 2 với 0% replay trên phần pool đã cạn class hiếm (`has_rare` còn `11.27%`) gây *negative diminishing returns / sequential drift*. Release Gate 3 cửa tự động **HOLD Vòng 2** và **DEPLOY `R1 E2_hard100` (`27.02%`)**; muốn Vòng 2 tăng tiếp cần train cộng dồn (`D_base + R1_hard + R2_hard`).
- **TIDE Oracle ΔmAP trên Baseline (Workshop 10 Slide 15):** `Miss (FN)` `+57.28 pts` (`70.911` box) · `Loc` `+8.36 pts` (`41.308`) · `Cls` `+5.93 pts` (`3.105`) · `Bkg FP` `+1.31 pts` (`25.744`) · `Dup` `0.00 pts` (`571`).
- **Phân tích đối tượng & An toàn VRU (`R1 E2_hard100` vs `Baseline`):**
  - Cứu được **`5.021` ca `FN → TP`** (ròng **VRU `+182` đối tượng**), đồng thời **giảm `2.742` False Positives** (`29.420 → 26.678`, tức `FP/ảnh`: `2.94 → 2.67`, `-9.3%`).
  - **VRU mean AP** (`pedestrian/rider/motorcycle/bicycle`): tăng từ **`19.56%` → `22.14%` (`+2.58 điểm %`)**; tỷ lệ nhầm `rider → pedestrian` giảm `12.77% → 10.64%`, `truck → car` giảm `15.37% → 11.50%`, `motorcycle → bicycle` giảm `5.87% → 4.13%`.
- **ONNX Export & FPS Benchmark (`R1_E2_hard100`, `RTX 2060 SUPER`, `imgsz=640`, batch=1):**
  - `best.pt`: `19.8 MB` (`9.47M` params, `20.8 GFLOPs`) → `best.onnx` (`onnxslim`): `38.2 MB`.
  - **Ultralytics E2E FP16 trên khung hình 1280×720:** **`14.83 ms/frame` (`67.4 FPS`)** — vượt > 2,2× ngưỡng real-time 30 FPS của camera ADAS; PyTorch FP32 CUDA: `17.80 ms` (`56.2 FPS`); ONNX Runtime CPU (Core i3-8100): `85.09 ms` (`11.8 FPS`).
