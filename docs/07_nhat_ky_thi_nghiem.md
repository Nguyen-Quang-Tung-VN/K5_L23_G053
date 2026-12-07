# 07 — Nhật ký thí nghiệm

> Ghi mỗi lần chạy. Số liệu chính lấy từ `runs/results.csv` (slice `all` và `test_hard`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ | mAP | mAP50 | mAP test_hard | mAP night | AP rider | AP motor | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | 0 | baseline | yolo26s.pt | 10000 | – | | | | | | | | | |
| | 1 | E1_random | baseline | 4000 | 0 | | | | | | | | | |
| | 1 | E2_hard100 | baseline | 4000 | 0 | | | | | | | | | |
| | 1 | E3_mix70 | baseline | 2800 | 1200 | | | | | | | | | |
| | 1 | E4_mix50 | baseline | 2000 | 2000 | | | | | | | | | |
| | 2 | (winner) | round_1 winner | | | | | | | | | | | |

## Quyết định
| Ngày | Quyết định | Lý do / số liệu |
|---|---|---|
| | Top-3 edge case = | `edge_case_impact.csv` |
| | Tỷ lệ nhãn nhiễu top-200 = | `review_sheet.csv` |
| | Cấu hình thắng vòng 1 = | `round_1/winner.json` |

## Thay đổi config
| Ngày | Khoá | Cũ → Mới | Lý do |
|---|---|---|---|
