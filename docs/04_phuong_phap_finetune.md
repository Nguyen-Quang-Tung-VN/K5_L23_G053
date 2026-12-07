# 04 — Đào hard example và phương pháp fine-tune

## 1. Ghép prediction ↔ ground truth (`pipeline/matching.py`)
Với mỗi ảnh, prediction có `conf ≥ conf_thr (0.30)` được ghép tham lam theo conf giảm dần với GT
**cùng class** có IoU lớn nhất ≥ 0.5.

| Trạng thái | Ý nghĩa |
|---|---|
| `tp` | Đúng, IoU ≥ 0.75 |
| `tp_loose` | Đúng class nhưng box lệch (0.5 ≤ IoU < 0.75) |
| `fn` | GT bị bỏ sót |
| `fp_cls` | Pred trùng vị trí GT khác class → **nhầm class** |
| `fp_dup` | Pred trùng GT cùng class đã được ghép → trùng lặp |
| `fp_bg` | Pred ở nền, không có GT nào |

## 2. Điểm khó từng ảnh (`pipeline/mine.py`)
```
raw = fn_weight · Σ_fn w_c + fp_weight · Σ_(fp_bg, fp_dup) w_c
    + cls_conf_weight · Σ_fp_cls w_c + loc_weight · Σ_tp_loose w_c
hard_score = raw / sqrt(max(n_gt, 1))          # normalize: sqrt_gt
w_c = (1 / tần_suất_class_trong_D_base)^0.5,  chuẩn hoá mean = 1   # class hiếm nặng hơn
```
**Bẫy 1 — ảnh đông vật thể:** không chuẩn hoá thì tập hard toàn phố đông → `sqrt_gt`.
**Bẫy 2 — nhãn thiếu:** BDD có box thiếu nhãn → model đúng nhưng bị tính FP.
→ `pipeline/review.py` render top-200, nhóm chia nhau xem, điền `review_sheet.csv`
(cột `label_issue`) để **ước lượng tỷ lệ nhãn nhiễu** — đưa con số vào báo cáo.

## 3. Hai phương pháp của nhóm
| | Phương pháp 1: 100% edge case | Phương pháp 2: trộn edge + easy |
|---|---|---|
| Dự đoán | Tăng mạnh trên D_test_hard, **tụt** trên ảnh ban ngày/dễ | Giữ mAP tổng, vẫn tăng trên edge case |
| Rủi ro | Catastrophic forgetting, lệch phân phối, khuếch đại nhãn nhiễu | Tăng ở edge case có thể ít hơn PP1 |
| Kết luận | Phải chứng minh bằng số — khả năng cao PP2 thắng | |

## 4. Ma trận thí nghiệm (cùng tổng 4.000 ảnh, cùng epoch, cùng seed)
| ID | Ảnh mới từ pool | Ảnh dễ (replay D_base) | Mục đích |
|---|---|---|---|
| E0 baseline | — | — | Mốc |
| E1_random | 4.000 random | 0 | **Đối chứng bắt buộc** |
| E2_hard100 | 4.000 hard | 0 | Phương pháp 1 |
| E3_mix70 | 2.800 hard | 1.200 | Phương pháp 2 (70:30) |
| E4_mix50 | 2.000 hard | 2.000 | Ablation tỷ lệ trộn |
| E5 (tuỳ chọn) | toàn bộ pool | D_base | Cận trên — so chi phí/lợi ích |

Ghi chú công bằng: E3/E4 dùng **ít ảnh mới hơn** E1/E2 (2.8k, 2k) → nếu E3 vẫn thắng E1
thì đó là lợi thế kép: tốt hơn **và** rẻ nhãn hơn.

## 5. Cấu hình fine-tune (`configs/project.yaml → finetune`)
- Khởi tạo từ `best.pt` của model trước. `optimizer: SGD` (đặt rõ, vì `auto` bỏ qua lr0).
- `lr0 = 0.001` (~1/10), `lrf = 0.1`, 20 epoch, warmup 1, mosaic bật, `close_mosaic: 3`.
- Ablation phụ (nếu dư thời gian): `freeze: 10` (freeze backbone).
- `imgsz: 640` cố định mọi thí nghiệm.

## 6. Báo cáo cho mỗi thí nghiệm (`runs/results.csv`)
mAP, mAP50, AP_s/m/l, AP từng class × lát cắt (all, test_hard, night, rain_snow, has_rare,
many_small, crowded...), số ảnh mới phải gán nhãn.
