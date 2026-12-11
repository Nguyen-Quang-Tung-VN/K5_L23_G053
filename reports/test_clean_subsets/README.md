# Clean Test Subsets (`test_300_clean` & `test_200_clean`)

> **Nguồn:** Rút từ tập `D_test` (`bdd100k det_val`, 10,000 ảnh gốc, không trùng `D_base`/`D_pool`/`D_dev`).  
> **Quy ước repo:** Chỉ lưu danh sách tên file ảnh (`.txt`) và bảng số liệu (`.csv`), **không commit ảnh `.jpg` hay trọng số `.pt`**.

## 1. Danh sách file
- `test_500_ids.txt` — **500 ảnh** lấy mẫu phân tầng mù (`seed=42`) theo `timeofday × weather` từ `D_test` (`309` `test_hard` [61.8%] / `191` `test_normal` [38.2%]).
- `test_500_hard_ids.txt` (`309` ảnh) · `test_500_normal_ids.txt` (`191` ảnh) — tách theo định nghĩa dự án `test_hard = night ∪ rain_snow ∪ has_rare`.
- **`test_300_clean_gt_ids.txt`** — **300 ảnh sạch GT** lọc từ `test_500`, giữ nguyên tỷ lệ **`185` `test_hard` (61.7%) / `115` `test_normal` (38.3%)** (loại 200 ảnh có dấu hiệu thiếu nhãn GT / box `< 8px` cao nhất).
- **`test_200_clean_gt_ids.txt`** — **200 ảnh sạch GT** lọc từ `test_500`, giữ nguyên tỷ lệ **`124` `test_hard` (62.0%) / `76` `test_normal` (38.0%)** (`0` box trùng `IoU ≥ 0.85`, `0.00%` box `< 8px`, `night = 46.0%`).
- `eval_slices_6cls_test500.csv` — Bảng đối chiếu `pycocotools` theo 9 lát cắt trên `test_500`.

## 2. Kết quả tham chiếu (`pycocotools`, 6 lớp `pedestrian, car, truck, bus, traffic light, traffic sign`)

| Tập test | Số ảnh (`hard`/`normal`) | `base960_6cls` (`960`) | `r1_5200_960` (`960`) | `r1_5200_960` (`infer_1280`) |
|---|---:|---:|---:|---:|
| `test_500` gốc | 500 (`309`/`191`) | 64.32% / 37.57% | 66.09% / 39.14% | **67.37%** / **39.43%** |
| **`test_300_clean`** | 300 (`185`/`115`) | 68.69% / 40.71% | 70.74% / 42.51% | **71.62%** / **42.59%** |
| **`test_200_clean`** | 200 (`124`/`76`) | 72.24% / 43.17% | 74.45% / 44.73% | **76.81%** / **46.14%** |

*(Đơn vị: `mAP50` / `mAP@50:95`.)*
