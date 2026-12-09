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
- [x] Top-3 edge case theo impact: **vật nhỏ (`size=small`)** / **vật bị che khuất (`occluded=True`)** / **ban đêm (`night`) + nhóm xe 2 bánh (`motorcycle`, `rider`, `bicycle`)**
- [x] Có cần sửa `test_hard_union` không? **Không** — giữ night ∪ rain_snow ∪ has_rare (lý do ở mục "Lát cắt báo cáo" bên dưới).

### Kết quả baseline M0 (mốc M2)
YOLO26s, 60 epoch, train trên D_base (10.000 ảnh), đánh giá trên D_test (10.000 ảnh). Nguồn: `runs/baseline/eval/`.

**Tổng (`all`):**

| mAP@50:95 | mAP@50 | mAP@75 | APs | APm | APl | AR |
|---|---|---|---|---|---|---|
| 25.19% | 46.12% | 23.28% | **9.60%** | 29.57% | 48.91% | 34.23% |

**Theo lát cắt ảnh** (xếp từ tốt đến kém):

| Lát cắt | Số ảnh | mAP@50:95 | mAP@50 |
|---|---|---|---|
| daytime | 5.258 | 26.28% | 47.33% |
| has_rare | 2.017 | 25.47% | 47.09% |
| dawn_dusk | 778 | 25.27% | 46.32% |
| **test_hard** | 6.201 | 24.92% | 46.40% |
| rain_snow | 1.507 | 24.14% | 43.99% |
| crowded | 1.277 | 23.26% | 44.19% |
| many_small | 2.423 | 22.79% | 43.45% |
| **night** | 3.929 | **22.64%** | **42.50%** |

**Theo class (AP@50:95):**
- Yếu nhất: `motorcycle` 16.40% · `rider` 16.72% · `bicycle` 17.12% · `traffic light` 21.56%.
- Mạnh nhất: `car` 46.69% · `bus` 36.92% · `truck` 35.35%.
- `train` = 0.0% — quá hiếm, đúng như giả thuyết; chỉ ghi chú, không dùng làm edge case.

### Top-3 edge case (từ `edge_case_impact.csv`)

| # | Edge case | Bằng chứng | Impact |
|---|---|---|---|
| 1 | **Vật nhỏ** (`size=small`) | Recall 0.463; chiếm **55.44%** tổng số box; lát cắt `many_small` mAP 22.79%; APs chỉ 9.60% so với APl 48.91% | **0.0865** (lớn nhất) |
| 2 | **Vật bị che khuất** (`occluded=True`) | Recall 0.546; chiếm 48.31% tổng số box | 0.0349 |
| 3 | **Ban đêm + xe 2 bánh** | `night` chiếm 39.29% tập test, mAP tụt xuống 22.64% (thấp nhất trong các lát cắt); `motorcycle`/`rider`/`bicycle` là 3 class thấp nhất bảng (16.40%–17.12%) | `night` 0.0100; mỗi class 2 bánh 0.0081–0.0088 |

Lưu ý khi đọc: impact của #1, #2 tính theo **recall của box**, còn của `night` và class tính theo **mAP/AP** — hai thang
khác nhau, nên so thứ hạng **trong cùng loại** (`type`) chứ không so trực tiếp con số giữa các loại.

So với giả thuyết ban đầu: vật nhỏ, ban đêm, class 2 bánh **đúng** là nhóm ưu tiên ⭐⭐⭐; vật bị che khuất **nặng hơn dự kiến**
(từ ⭐⭐ lên top-2); mưa/tuyết kém hơn tổng nhưng nhẹ hơn ban đêm (24.14% so với 22.64%); `train` đúng là không cứu được.

### Vì sao top-3 này định hướng đào hard example ở vòng 1
`hard_score` (doc 04) cộng **bỏ sót (FN)**, báo nhầm, nhầm class, box lệch — có trọng số class — rồi chia √(số vật trong ảnh).
Ba edge case trên chính là nơi sinh ra nhiều FN nhất, nên vòng 1 **không cần thêm luật riêng** cho từng edge case:
- **Vật nhỏ, bị che khuất:** recall chỉ 0.463 và 0.546 → ảnh có nhiều vật loại này có nhiều FN → `hard_score` cao.
  Chia √(số vật) giữ cho tập khó không chỉ toàn phố đông xe (`crowded`).
- **Xe 2 bánh:** trọng số class `w_c` làm mỗi lỗi ở `motorcycle`/`rider`/`bicycle` nặng hơn lỗi ở `car`;
  `class_weight_cap: rare` chặn `train` lấn át, nên ngân sách dồn đúng vào 3 class yếu nhất này.
- **Ban đêm:** không có trọng số riêng, nhưng mAP thấp nhất → nhiều lỗi hơn → tự được chọn nhiều hơn.

**Kiểm chứng sau khi đào (P1, Ngày 2):** trong `selection_summary.csv`, tập ảnh khó phải có tỷ lệ `night`, `has_rare`
và `mean_n_small` **cao hơn** pool. Nếu không → xem lại trọng số trong `configs/project.yaml` trước khi train E2–E4.

### Lát cắt báo cáo (`test_hard_union`): giữ nguyên
- D_test_hard được cố định **trước khi** có baseline. Đổi định nghĩa sau khi đã thấy kết quả là chọn tập đo theo số liệu → mất tính khách quan.
- D_test_hard (6.201 ảnh) chiếm phần lớn tập test nên mAP 24.92% chỉ thấp hơn tổng (25.19%) một chút; `has_rare` (25.47%)
  thậm chí cao hơn tổng — ở cấp ảnh, class hiếm không phải lát cắt khó, cái khó nằm ở **AP của chính class đó**.
- Vì vậy báo cáo cuối dùng thêm, ngoài `all` và `test_hard`: mAP lát cắt **`night`** và **`many_small`**, và AP từng class
  **`motorcycle`/`rider`/`bicycle`** — đây mới là chỗ đo rõ edge case có được cải thiện hay không.
