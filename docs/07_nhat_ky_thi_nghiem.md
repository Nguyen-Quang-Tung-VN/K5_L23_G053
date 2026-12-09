# 07 — Nhật ký thí nghiệm

> Ghi mỗi lần chạy. Số liệu chính lấy từ `runs/results.csv` (slice `all` và `test_hard`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ | mAP | mAP50 | mAP test_hard | mAP night | AP rider | AP motor | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 09/12/2026 | 0 | baseline | yolo26s.pt | 10000 | – | 25.19 | 46.12 | 24.92 | 22.64 | 16.72 | 16.40 | 3.40 h | Hưng | T4 batch=16, 60 epochs |
| | 1 | E0_continue | baseline | 0 | 4000 | | | | | | | | | đối chứng, không thể thắng |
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
| | Tỷ lệ nhãn nhiễu top-200 = | `review_sheet.csv` |
| | Cấu hình thắng vòng 1 = | `round_1/winner.json` |
| | Winner hơn E1_random có ý nghĩa? Δ = … [CI …] | `round_1/significance/bootstrap_ci.md` |
| | Spearman(unc_score, hard_score) = | `round_1/mining/mining_summary.json` |

## Thay đổi config
| Ngày | Khoá | Cũ → Mới | Lý do |
|---|---|---|---|
| 2026-12-09 | `mining.class_weight_cap` | (không có) → `rare` | Trên D_base thật, class `train` (25 box) có w = 5,21 = 63× `car`, chiếm 52% tổng trọng số; một dự đoán `train` báo nhầm lấn át cả `hard_score` lẫn `unc_score`. Cap bằng class hiếm nặng nhất (`motorcycle`) → `train` ≈ 16× `car`; thứ hạng giữa 9 class còn lại không đổi (P3) |
