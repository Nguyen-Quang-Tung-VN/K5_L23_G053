# 02 — Edge cases: định nghĩa và ưu tiên

## Nguyên tắc
mAP = **trung bình cộng AP của 10 class**, mỗi class nặng 1/10. Vì vậy edge case "đáng tiền" là
edge case **kéo mAP xuống nhiều nhất**, không phải edge case nghe hay nhất.

## Giả thuyết ban đầu (kiểm chứng bằng baseline ở ngày 2)

| Edge case | Lý do ảnh hưởng mAP | Ưu tiên |
|---|---|---|
| Class hiếm: rider, motorcycle, bicycle, bus | Ít mẫu (rider ~4.5k box, motor ~3k vs car ~700k) nhưng mỗi class = 1/10 mAP | ⭐⭐⭐ |
| Vật nhỏ (< 32×32 px): traffic light, traffic sign, người xa | Rất đông; AP ở IoU cao sụp vì lệch vài pixel | ⭐⭐⭐ |
| Ban đêm | ~40% ảnh BDD → ảnh hưởng toàn tập test | ⭐⭐⭐ |
| Bị che / cắt (occluded/truncated) | BDD có cờ sẵn từng box | ⭐⭐ |
| Mưa, tuyết | ~15% ảnh | ⭐ |
| Sương mù | ~130 ảnh / 70k → không đủ thống kê | ✗ |
| Class `train` | ~136 box toàn tập → AP≈0, mining không cứu được. Báo cáo riêng | ✗ |

## Cách xác định bằng số liệu (tự động trong `pipeline/evaluate.py`)
Sau khi đánh giá baseline, file `runs/baseline/eval/edge_case_impact.csv` xếp hạng:

- **Lát cắt ảnh** (night, rain_snow, has_rare...):
  `impact = (mAP_all − mAP_slice) × tỷ_lệ_ảnh_slice`
- **Class:** `impact = (mean_AP − AP_c) / số_class` = phần mAP bị mất do class đó.
- **Lát cắt box** (small/medium/large, occluded, truncated, timeofday) dùng recall ở `conf_thr`:
  `impact = (recall_all − recall_slice) × tỷ_lệ_box_slice`

Ngoài ra `error_breakdown.json` chia lỗi theo loại: bỏ sót (FN), báo nhầm nền (fp_bg),
nhầm class (fp_cls), trùng (fp_dup), box lệch (tp_loose) — tương tự phân tích TIDE.

## Định nghĩa chính thức (chốt sau baseline — điền vào đây)
- Edge case cấp ảnh = ảnh có `hard_score` cao (xem doc 04) — bao gồm mọi loại lỗi.
- Lát cắt báo cáo = `test_hard_union` trong config (mặc định: night ∪ rain_snow ∪ has_rare).
- [ ] Top-3 edge case theo impact: ______ / ______ / ______
- [ ] Có cần sửa `test_hard_union` không? ______
