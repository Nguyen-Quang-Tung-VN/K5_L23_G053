# Dàn ý slide thuyết trình — Hard Example Fine-Tuning trên BDD100K

> Người phụ trách: **P5 — A Tuấn**. Slide 1–6 dựng ngay được (không cần số liệu thí nghiệm).
> Slide 7–10 là **chỗ trống** — chỉ điền khi có số trong `runs/results.csv` (không chép tay, không đoán trước).
> Mỗi slide: ý chính · nội dung · hình gợi ý · câu nói khi thuyết trình · nguồn.
> Thời lượng gợi ý: ~12 phút (slide 1–6: 6 phút, slide 7–10: 6 phút) + demo 3 phút.

---

## Slide 1 — Tên đề tài và bài toán
**Ý chính:** Chỉ fine-tune bằng những ảnh model đang làm sai.

- Đề tài: **Hard Example Fine-Tuning** — Object Detection trên **BDD100K**, model **YOLO26s** (Ultralytics).
- Nhóm K5_L23_G053 · 5 người · 7 ngày · Colab Pro (5 tài khoản chạy song song).
- Bài toán: model phát hiện vật thể đã train xong nhưng sai nhiều ở đêm, mưa/tuyết, class hiếm.
  Thêm dữ liệu ngẫu nhiên thì tốn nhãn mà không nhắm đúng chỗ yếu.
- "Edge case" do nhóm **tự định nghĩa** bằng metadata (thời điểm, thời tiết, class hiếm) và lỗi của model.

**Hình:** 1 ảnh BDD ban đêm/mưa có box bỏ sót (lấy từ `runs/round_1/mining/review/`, màu vàng = bỏ sót).
**Nói:** "Câu hỏi của nhóm: với cùng ngân sách ảnh, chọn ảnh model đang sai có giúp model tiến bộ nhanh hơn chọn ngẫu nhiên không?"
**Nguồn:** `docs/01_de_tai_va_muc_tieu.md`

---

## Slide 2 — Vì sao bài toán này có thật: data engine của ADAS
**Ý chính:** Không ai gán nhãn được hết dữ liệu — phải chọn.

- Đội xe tự lái / ADAS thu hàng triệu giờ video; gán nhãn box rất đắt → chỉ gán nhãn đoạn model **sai hoặc không chắc**,
  train lại, lặp lại ("data engine").
- Đo trực tiếp trong dự án: **số ảnh mới cần nhãn** (`n_new`) so với **mức tăng mAP**.
- Cùng vòng lặp áp dụng cho MLOps / continual learning, camera giao thông, kiểm tra lỗi sản phẩm, y tế.

**Hình:** sơ đồ vòng tròn 4 bước: thu dữ liệu → model chạy → chọn ảnh khó → gán nhãn + train lại.
**Nói:** "Dự án này là phiên bản thu nhỏ của vòng lặp đó, chạy được bằng một lệnh."
**Nguồn:** `docs/08_ung_dung_thuc_te.md`
**Lưu ý:** câu chốt "chọn đúng ảnh model đang sai giúp tiến bộ nhanh hơn ngẫu nhiên" **chỉ dùng ở slide 10, sau khi có số liệu E1 vs E3**.

---

## Slide 3 — Câu hỏi nghiên cứu và tiêu chí thành công
**Ý chính:** 4 câu hỏi, mỗi câu trả lời bằng một cặp thí nghiệm có khoảng tin cậy.

| | Câu hỏi | Trả lời bằng |
|---|---|---|
| RQ1 | Cùng K ảnh mới, chọn ảnh khó có hơn chọn ngẫu nhiên? | E2/E3 so với E1 |
| RQ2 | 100% ảnh khó hay trộn ảnh khó + dễ? Tỷ lệ nào? | E2 vs E3 vs E4 |
| RQ3 | Lặp vòng 2 còn tăng không? | Vòng 2 vs vòng 1 |
| RQ4 | Ảnh chưa có nhãn: chọn theo độ bất định giữ được bao nhiêu? | E5 so với E3 và E1 |

**Tiêu chí thành công:**
- Cấu hình tốt nhất **> E1_random** trên D_test_hard và **không thua** trên mAP tổng.
- Có bảng **edge case impact** giải thích vì sao chọn các edge case.
- Một vòng chạy lại bằng **1 lệnh** (`run_round.py`); demo so sánh trực quan baseline vs model mới.
- Chỉ số chính: COCO **mAP@0.5:0.95**; phụ: mAP50, AP từng class, mAP từng lát cắt.

**Nói:** "Mọi kết luận đều kèm khoảng tin cậy 95% — chênh lệch nhỏ có thể chỉ là may rủi."
**Nguồn:** `docs/01_de_tai_va_muc_tieu.md`

---

## Slide 4 — Dữ liệu: chia 4 bộ và D_test_hard theo metadata
**Ý chính:** Chia cố định, phân tầng, không trùng ảnh; tập khó định nghĩa **trước** khi train.

| Bộ | Số ảnh | Vai trò |
|---|---|---|
| D_base | 10.000 | Train baseline |
| D_pool | 20.000 | Mỏ đào ảnh khó (= 5× ngân sách K = 4.000) |
| D_dev | 2.000 | Early stopping |
| D_test | 10.000 | BDD val chính thức — **không bao giờ đào trên tập này** |

- Nhãn **Detection 2020 (`det_20`)**, 10 class. Lấy mẫu **phân tầng** theo thời điểm × thời tiết (seed 42).
- Kiểm chứng: tỷ lệ night 40,0 / 40,0 / 40,1 / 39,3% ở 4 bộ; ba bộ train lệch tối đa **0,03 điểm %** so với BDD train;
  **tổng ảnh trùng = 0**.
- **D_test_hard** = night ∪ rain_snow ∪ has_rare = **6.201 ảnh (62% D_test)**: night 3.929 · rain_snow 1.507 · has_rare 2.017.
- Vì sao theo metadata, không theo lỗi baseline: lọc theo ảnh baseline làm sai → model nào sau đó cũng "tăng" nhờ
  **hồi quy về trung bình** → số bị thổi phồng.

**Hình:** bảng 4 bộ + biểu đồ cột tỷ lệ night/rain/snow giữa 4 bộ (số trong `docs/03b`); 1 ô từ `sample_boxes_check.jpg`.
**Nói:** "Tập khó cố định trước khi train, như nhau cho mọi model — đó là điều kiện để so sánh công bằng."
**Nguồn:** `docs/03_chia_du_lieu.md`, `docs/03b_chon_du_lieu_va_ly_do.md`

---

## Slide 5 — Đào ảnh khó và ma trận thí nghiệm E0–E5
**Ý chính:** Hai cách chấm "độ khó": có nhãn (`hard_score`) và không cần nhãn (`unc_score`).

- **`hard_score`** (cần nhãn): ghép dự đoán ↔ nhãn, cộng lỗi có trọng số class:
  bỏ sót + báo nhầm/báo trùng + nhầm class + 0,5 × box lệch, chia √(số vật trong ảnh) để ảnh đông xe không tự thắng.
- **`unc_score`** (không cần nhãn): cộng `4·conf·(1−conf)` của mọi dự đoán — cao nhất khi model phân vân (conf ≈ 0,5).
- Trọng số class: class hiếm nặng hơn; **giới hạn** để class cực hiếm `train` (25 box) không lấn át.

| ID | Ảnh mới từ pool | Ảnh dễ (D_base) | Cần nhãn để chọn? | Câu hỏi |
|---|---|---|---|---|
| E0_continue | 0 | 4.000 | — | Chỉ train lâu hơn có tự tăng? (đối chứng) |
| **E1_random** | 4.000 ngẫu nhiên | 0 | không | **Đối chứng bắt buộc** |
| E2_hard100 | 4.000 khó | 0 | có | 100% ảnh khó |
| E3_mix70 | 2.800 khó | 1.200 | có | Trộn 70:30 |
| E4_mix50 | 2.000 khó | 2.000 | có | Trộn 50:50 |
| E5_uncertainty | 2.800 bất định | 1.200 | **không** | Bản dùng được ngoài thực tế |

Cùng tổng 4.000 ảnh, cùng epoch, cùng seed — chỉ khác **dữ liệu**.
**Hình:** 1 ảnh review (xanh = đúng, vàng = bỏ sót, đỏ = báo nhầm, cam = nhầm class).
**Nói:** "E3 dùng ít ảnh mới hơn E1 — nếu E3 vẫn thắng thì vừa tốt hơn vừa rẻ nhãn hơn."
**Nguồn:** `docs/04_phuong_phap_finetune.md`

---

## Slide 6 — Pipeline khép kín và kiểm định thống kê
**Ý chính:** Một lệnh = một vòng; mỗi kết luận có khoảng tin cậy 95%.

- Vòng lặp: **mine → build → review → train → eval → winner → significance** (`run_round.py --round r`).
  Vòng 2 tự khởi tạo từ model thắng, bỏ ảnh đã dùng, đào trên 16.000 ảnh pool còn lại.
- Mọi tham số trong `configs/project.yaml`; seed cố định; mỗi vòng chỉ đổi config.
- **Paired bootstrap:** lấy mẫu lại 10.000 ảnh test có hoàn lại (cùng mẫu cho mọi model), tính lại mAP → khoảng tin cậy
  95% của Δ mAP so với E1_random, E0_continue, baseline.
- Quy tắc: chỉ nói "A tốt hơn B" khi khoảng tin cậy **không chứa 0**; còn lại ghi "chưa phân biệt được".

**Hình:** sơ đồ vòng lặp (vẽ lại từ `docs/05`).
**Nói:** "Pipeline này thay D_pool bằng dữ liệu mới của đội xe là chạy lại được."
**Nguồn:** `docs/05_vong_lap_pipeline.md`, `docs/04_phuong_phap_finetune.md` mục 4b

---

## Slide 7 — [ĐÃ ĐIỀN SỐ LIỆU · M2] Baseline sai ở đâu & Audit 55,5% nhãn nhiễu
- Hình: `01_edge_case_impact.png`, `07_weak_slice_heatmap.png`, `08_confusion_and_tide.png`.
- Số liệu Baseline M0 (`D_test` 10.000 ảnh): **mAP = 25.19%** · mAP50 = **46.12%** · `Test_hard` = **24.92%** · `Test_normal` = **29.09%** · `night` = **22.64%** · AP `rider` = **16.72%** · AP `motorcycle` = **16.40%** · VRU mean AP = **19.56%**.
- **Top-3 edge case (`edge_case_impact.csv`):** (1) Vật nhỏ `size=small` (recall `46.3%`, chiếm `55.4%` box → giới hạn độ phân giải `imgsz=640`), (2) Vật bị che khuất `occluded=True` (recall `54.6%`), (3) Ban đêm `night` (`22.64%`) + xe 2 bánh (`motorcycle`/`rider`/`bicycle`).
- **TIDE Oracle ΔmAP (Workshop 10 Slide 15):** `Miss (FN)` **`+57.28 pts`** (`70.911` box) · `Loc` `+8.36 pts` · `Cls` `+5.93 pts` · `Bkg FP` `+1.31 pts` · `Dup` `0.00 pts`.
- **Audit thủ công Top-200 ảnh khó nhất (`review_sheet.csv`, Workshop 10 Slide 21):** **`55.5%` (`111/200`) là lỗi nhãn GT gốc BDD100K** (`50` thiếu nhãn = `25.0%`, `41` lệch/gộp/trùng box = `20.5%`, `20` sai class = `10.0%`), **`44.5%` (`89/200`) là lỗi thật của model**.

## Slide 8 — [ĐÃ ĐIỀN SỐ LIỆU · M3] Kết quả vòng 1: E0–E5 & Kiểm định Bootstrap 95% CI
- Hình: `02_map_by_experiment.png`, `06_bootstrap_ci.png`, `03_class_ap_delta.png`, `09_plasticity_vs_stability.png`.
- **Cấu hình thắng Vòng 1 = `E2_hard100`** (`mAP = 27.02%`, `mAP50 = 48.75%`, dẫn đầu **10/10 lát cắt** gồm cả `Test_hard = 26.87%` và `Test_normal = 30.25%`):
  - **RQ1 (Hard vs Random):** **CÓ ✔** — `E2_hard100` vượt `E1_random` (`26.16%`) **`+0.86 pts` `[+0.68, +1.09]`** (`p = 0.000` ✔); trên `Test_hard` vượt **`+0.92 pts` `[+0.73, +1.15]`** (`p = 0.000` ✔).
  - **RQ2 (100% Hard vs Mix):** **100% Hard thắng ✔** — `E2_hard100` (`27.02%`) > `E3_mix70` (`26.88%`) > `E4_mix50` (`26.54%`), không bị catastrophic forgetting (`Test_normal` tăng `+1.16 pts` lên `30.25%`!).
  - **Đối chứng `E0_continue`:** `25.05%` (`-0.14 pts`, `p = 1.000`) → khẳng định train thêm epoch trên dữ liệu cũ không có lợi.
  - **RQ4 (Label-free `E5_uncertainty`):** **`26.66%`** — giữ lại **80.3%** mức tăng của `E2_hard100`, vượt `E1_random` **`+0.50 pts` `[+0.30, +0.70]`** (`p = 0.000` ✔), `Spearman(unc_score, hard_score) = 0.7413`.
- **Cấp đối tượng & VRU:** `R1 E2_hard100` cứu **`5.021` ca `FN → TP`** (`+182` ròng VRU), giảm **`2.742` FP** (`FP/ảnh`: `2.94 → 2.67`), nâng **VRU mean AP** từ **`19.56% → 22.14%` (`+2.58 pts`)**, giảm nhầm `rider→pedestrian` (`12.77% → 10.64%`) và `truck→car` (`15.37% → 11.50%`).

## Slide 9 — [ĐÃ ĐIỀN SỐ LIỆU · M4–M6] Vòng 2 (Cách A vs Cách B), Release Gate & Demo Streamlit
- Hình: `05_rounds.png`, `10_noise_audit_and_rescued.png`, và benchmark ONNX FPS.
- **RQ3 (Vòng 2 — 16.000 ảnh `D_pool` còn lại, 0 ảnh trùng Vòng 1):**
  - **Cách B (`E2_r2_clean_strat` — bỏ phạt `fp_bg ≥ 0.55`, quota `has_rare/rain_snow/night`, giảm 32.1% bẫy nhiễu):** `mAP = 26.34%`, `Test_hard = 26.28%` — **thắng có ý nghĩa thống kê trước Cách A (`E2_hard100` R2: `26.14%` / `25.88%`)** với `Δ_all = +0.20 [+0.03, +0.37]` (`p = 0.010` ✔) và `Δ_hard = +0.40 [+0.21, +0.60]` (`p = 0.000` ✔).
  - Tuy nhiên, cả 2 mô hình Vòng 2 đều **giảm so với Champion Vòng 1 (`27.02%`)** (`-0.69` / `-0.88 pts`, `p = 1.000`) do fine-tune nối tiếp 0% replay khi `D_pool` đã cạn class hiếm (`has_rare` còn `11.3%`) → **MLOps Release Gate tự động HOLD Vòng 2 và DEPLOY `R1 E2_hard100` (`27.02%`)**.
- **Triển khai & Demo trực tiếp:**
  - Export ONNX (`onnxslim`, `38.2 MB`), đo trên `RTX 2060 SUPER` (1280×720): **`67.4 FPS` (`14.83 ms/frame`)** — gấp > 2,2× chuẩn real-time 30 FPS ADAS.
  - **Streamlit Storytelling Dashboard 5 tab (`streamlit run demo/streamlit_app.py`):** Ma trận điểm yếu 2D · Trình duyệt 200 ảnh Audit 55,5% + xuất CVAT 1.1 XML · Bảng Release Gate & Bootstrap CI · So sánh ảnh (`Baseline` vs `R1 Winner` trên Top ca cứu `FN → TP` + ảnh ngoài miền) · So sánh Video `.mp4` & ONNX FPS.

## Slide 10 — [ĐÃ ĐIỀN SỐ LIỆU · M5–M6] Kết luận, Root Cause (Data vs Model) & Hướng tiếp
- **Kết luận chính (đạt ✔ Bootstrap 95% CI):** Chọn đúng ảnh model làm sai (`E2_hard100`) giúp YOLO26s tăng **`+1.83 điểm %` mAP** (`+2.58 pts` VRU AP) — vượt trội so với chọn ngẫu nhiên (`+0.86 pts`, `p = 0.000`), không làm tụt `Test_normal` (`+1.16 pts`), và bản không cần nhãn `E5_uncertainty` vẫn giữ được **80,3%** hiệu quả.
- **Phân tách Root Cause (Workshop 10 Slide 24 & 27):**
  - *Team Data:* Sửa `55.5%` nhãn nhiễu ở đỉnh (`high-conf FP` → CVAT XML), chuẩn hóa guideline `rider/pedestrian` & `truck/car`, gộp cộng dồn (`D_base + R1 + R2`) thay vì fine-tune nối tiếp 0% replay khi chạy nhiều vòng.
  - *Team Model:* Vật nhỏ `< 32² px` chiếm `55.4%` box nhưng APs vẫn thấp (`~10%`) → cần tăng độ phân giải (`imgsz=960/1280`), SAHI hoặc P2 small-object head ở giai đoạn kế tiếp.
- **Giới hạn minh bạch:** Mỗi cấu hình chạy 1 seed (`seed=42`, CI đo bất định tập `D_test`); đánh giá dùng `max_det = 300`; ONNX Runtime CUDA cần DLL CUDA 13 nên benchmark ORT chạy CPU (`11.8 FPS`) song song PyTorch GPU E2E (`67.4 FPS`).

---

## Hình và nguồn số liệu
| Hình | File (`reports/figures/`) | Nội dung |
|---|---|---|
| Edge case baseline | `01_edge_case_impact.png` | Top edge case kéo tụt baseline |
| mAP theo thí nghiệm | `02_map_by_experiment.png` | So sánh E0–E5 trên 5 lát cắt (gồm `test_normal`) |
| Δ AP từng class | `03_class_ap_delta.png` | Heatmap thay đổi AP 10 class vs baseline |
| Thành phần tập ảnh khó | `04_selection_composition.png` | Thành phần tập chọn so với `D_pool` |
| mAP qua các vòng | `05_rounds.png` | Tiến trình Baseline → R1 Winner → R2 (`all / test_hard / test_normal`) |
| Khoảng tin cậy bootstrap | `06_bootstrap_ci.png` | Paired Bootstrap 95% CI |
| Ma trận điểm yếu 2D | `07_weak_slice_heatmap.png` | `Timeofday × Weather` & `Điều kiện × Thuộc tính` (Workshop 09) |
| Confusion Matrix & TIDE | `08_confusion_and_tide.png` | Confusion Matrix (+Miss) & TIDE Oracle ΔmAP (Workshop 10) |
| Plasticity vs Stability | `09_plasticity_vs_stability.png` | `Δ Test_hard` vs `Δ Test_normal` & VRU Safety AP |
| Audit 55.5% & Cứu lỗi | `10_noise_audit_and_rescued.png` | Thanh Audit Top-200 & ca cứu `FN → TP` / giảm FP |
