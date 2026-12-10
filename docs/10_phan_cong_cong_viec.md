# 10 — Bảng phân công công việc

> Mỗi người tick `[x]` khi xong và ghi kết quả vào `docs/07_nhat_ky_thi_nghiem.md`.
> "Xong khi" = tiêu chí nghiệm thu; chưa đạt thì chưa tick.

## Vai trò
| Mã | Tên | Vai | Sở hữu file | Thí nghiệm ngày 3 |
|---|---|---|---|---|
| P1 | Học | Dữ liệu (kiểm tra) | kiểm tra `split_summary.csv` + `data_selection_report.md`, review nhãn nhiễu | E0_continue (+ review top-200) |
| P2 | Hưng | Train | `pipeline/train_baseline.py`, `pipeline/finetune.py`, quản lý compute | E1_random |
| P3 | Thế Anh | Mining & phân tích | `pipeline/matching.py`, `pipeline/mine.py`, `pipeline/review.py` | E2_hard100, rồi E5_uncertainty |
| P4 | Tùng (nhóm trưởng) | Chia dữ liệu + Thí nghiệm & đánh giá | `pipeline/prepare_data.py`, `data_selection_report.md`, `pipeline/build_mix.py`, `pipeline/evaluate.py`, `pipeline/significance.py`, `run_round.py` | E3_mix70 |
| P5 | A Tuấn | Demo & báo cáo | `demo/app.py`, `scripts/make_figures.py`, slide | E4_mix50 |

## Mốc của cả nhóm
| Mốc | Hạn | Người chịu trách nhiệm | Xong khi |
|---|---|---|---|
| M1 Dữ liệu sẵn sàng | Ngày 1, 12:00 | P4 (Tùng) | `verify_data` in `VERIFY PASSED`, `work.zip` trên Drive nhóm, `split_summary.csv` đúng số lượng, `data_selection_report.md` (tổng trùng = 0), `sample_boxes_check.jpg` |
| M2 Baseline + edge case | Ngày 2, 21:00 | P2 + P3 | `runs/baseline/eval/edge_case_impact.csv` có, top-3 edge case ghi vào `docs/02` |
| M3 Vòng 1 xong | Ngày 4, 18:00 | P4 | 6 thí nghiệm (E0–E5) có trong `results.csv`, `round_1/winner.json`, `round_1/significance/bootstrap_ci.md` |
| M4 Vòng 2 xong | Ngày 5, 21:00 | P4 | `round_2/winner.json`, biểu đồ `05_rounds.png` |
| M5 Đóng băng số liệu | Ngày 6, 12:00 | Cả nhóm | Không chạy thêm thí nghiệm; slide dùng số trong `results.csv` |
| M6 Demo + thuyết trình | Ngày 7 | P5 + cả nhóm | Tập dượt trọn vẹn 1 lần, demo chạy không lỗi |

## Việc từng ngày

### Ngày 1 — Dữ liệu + baseline bắt đầu
- [ ] **Cả nhóm:** họp khởi động 9:00; mở notebook của vai mình, chạy ô Setup rồi `!python tests/smoke_test.py` (phải in `SMOKE TEST PASSED`).
- [x] **P4 (Tùng):** chạy `notebooks/01_prepare_and_verify_data.ipynb`: giải nén BDD, `prepare_data --link-mode copy --export-doc`, `verify_data` (PASSED), zip `work.zip` lên Drive nhóm, commit `docs/03b_chon_du_lieu_va_ly_do.md`, gửi checklist M1 cho Hưng. *Xong khi:* M1.
- [x] **P1 (Học):** cùng P4 đọc `data_selection_report.md`: số ảnh 4 bộ, tỷ lệ night giữa các bộ lệch < 1 điểm %, tổng trùng = 0, nhãn đọc được là `det_20`. *Xong khi:* xác nhận trong nhóm chat.
- [x] **P2:** ngay khi có M1 → `notebooks/02_train_baseline.ipynb` theo `docs/handoff_p2_hung.md` (60 epoch). Theo dõi, `--resume` nếu ngắt. *Xong khi:* training đang chạy ổn.
- [x] **P3:** đọc kỹ `matching.py`, `mine.py`; thử `review.py` trên kết quả smoke test. *Xong khi:* giải thích được công thức `hard_score` cho nhóm.
- [x] **P4 (Tùng):** sau M1 đọc kỹ `evaluate.py`, `run_round.py`; chuẩn bị bảng `docs/07`. *Xong khi:* chạy được `evaluate` trên dữ liệu giả.
- [x] **P5:** dựng khung demo (`demo/app.py --share`), khung slide (mở đầu, ứng dụng thực tế `docs/08`). *Xong khi:* link demo mở được.

### Ngày 2 — Phân tích baseline, chuẩn bị vòng 1
- [x] **P2:** baseline xong → `evaluate --round 0 --exp baseline`. *Xong khi:* có `metrics_rows.csv` của baseline.
- [x] **P3:** đọc `edge_case_impact.csv` + `recall_breakdown.csv`, chốt top-3 edge case, điền `docs/02`. *Xong khi:* M2.
- [x] **P4:** `notebooks/03a_lead_mine_and_winner.ipynb` mục 1 (`run_round.py --round 1 --steps mine,build,review`). *Xong khi:* có 6 thư mục E0–E5 với `train.txt` trên Drive; ghi `spearman_unc_vs_hard = 0.7413` vào `docs/07`.
- [x] **P1:** kiểm tra `selection_summary.csv` — xác nhận `has_rare` (`67.07%` vs `20.69%`), `mean_n_small` (`16.36` vs `10.10`), `night` (`25.39%` vs `40.03%`).
- [x] **P5:** `make_figures.py` → upload các PNG baseline lên Drive `figures/` và đưa vào slide.
*(Nhắc P3 Thế Anh: rà soát & tick mục chốt `docs/02_edge_cases.md`.)*

> ⚠️ **Trước Ngày 3:** mỗi người kiểm tra loại GPU của tài khoản Colab mình trước khi chạy `E0`–`E5`.
> T4 (16 GB) cần `batch=16` và `chunk` nhỏ hơn (baseline đã chạy T4 với batch=16); A100/L4 giữ `batch=32`.
> Notebook 03 mục B tự chọn theo GPU: `run_round.py ... --batch 16 --chunk 200` trên T4. Báo `CUDA out of memory` → `--batch 8`.

### Ngày 3 — Chạy 6 thí nghiệm song song
- [x] **P1:** bật `run_round.py --round 1 --steps train,eval --exp E0_continue` (chạy nền), trong lúc chờ review top-200 ảnh khó (`round_1/mining/review/`), điền cột `label_issue` trong `review_sheet.csv`, tính tỷ lệ nhãn nhiễu.
- [x] **P2:** `run_round.py --round 1 --steps train,eval --exp E1_random`
- [x] **P3:** `run_round.py --round 1 --steps train,eval --exp E2_hard100`, xong thì `--exp E5_uncertainty` (ai rảnh GPU trước thì nhận E5)
- [x] **P4:** `run_round.py --round 1 --steps train,eval --exp E3_mix70`
- [x] **P5:** `run_round.py --round 1 --steps train,eval --exp E4_mix50`
- *Xong khi:* mỗi thí nghiệm có `eval/metrics_rows.csv` và một dòng trong `docs/07`.

### Ngày 4 — So sánh, chọn cấu hình thắng
- [x] **P4:** `run_round.py --round 1 --steps winner,significance` (bootstrap chạy CPU). *Xong khi:* M3.
- [x] **Cả nhóm (họp 14:00):** đọc `02_map_by_experiment.png`, `03_class_ap_delta.png`. Trả lời RQ1, RQ2 (`docs/01`). Ghi quyết định vào `docs/07`.
- [x] **P3 / nhánh `develop`:** phân tích vì sao cấu hình thắng tốt hơn (`diagnostics.py`: TIDE Oracle, Confusion Matrix, VRU, `Test_normal` Stability).
- [x] **P5 / nhánh `develop`:** cập nhật demo với model thắng (`demo/streamlit_app.py`).

### Ngày 5 — Vòng 2
- [x] **P1 (nhánh `develop`):** `run_round.py --round 2` (đối chứng Cách A `E2_hard100` vs Cách B `E2_r2_clean_strat` + Bootstrap 500 lần). *Xong khi:* M4.
- [x] **P1 (nhánh `develop`):** phân tích lỗi vòng 2 (`round_2/mining/mining_summary.json`, `bootstrap_ci.md`). Trả lời RQ3 & chốt MLOps Release Gate.
- [x] **P1 (nhánh `develop`):** xuất trọn bộ 10 biểu đồ (`01`–`10`), ONNX benchmark, điền toàn bộ số liệu trong `docs/slide_outline.md`.

### Ngày 6 — Đóng băng, demo, báo cáo
- [x] **Nhánh `develop`:** M5 đóng băng số liệu đầy đủ (9 model × 10 lát cắt trong `runs/results.csv`).
- [x] **Nhánh `develop`:** Demo Streamlit 5 tab hoàn chỉnh (`demo/streamlit_app.py`): Tổng quan & Ma trận điểm yếu 2D, Audit 55.5% & CVAT XML, Kết quả R1–R2 & Release Gate, Phòng Lab so sánh ảnh (Top ca `FN→TP` + Ground Truth + tải ảnh ngoài), Video `.mp4` & ONNX FPS.
- [x] **Nhánh `develop`:** Hoàn thiện toàn bộ nội dung số liệu Slide 7–10 trong `docs/slide_outline.md`.

### Ngày 7 — Dự phòng + tập dượt
- [ ] Tập dượt trọn bài 2 lần, bấm giờ. Quay video demo dự phòng (lỡ mạng/Colab lỗi).
- [ ] Kiểm tra checklist cuối trong `docs/09_rui_ro_va_luu_y.md`.

## Trạng thái (cập nhật ở standup 9:00)
| Ngày | P1 | P2 | P3 | P4 | P5 | Vướng mắc |
|---|---|---|---|---|---|---|
| 1 | ✔ Duyệt báo cáo chia dữ liệu, xác nhận 4 tiêu chí M1 | ⏳ Đang train baseline (60 epoch) | ✔ Đọc `matching`/`mine`/`review`; đề xuất cap trọng số class `train` → đã thêm `class_weight_cap: rare` | ✔ M1 xong; kiểm tra `evaluate`/`significance`/`run_round` trên dữ liệu giả (sửa lỗi khi model không ra dự đoán nào) | ✔ Kiểm tra 6 biểu đồ + `build_ui` (Gradio) trên dữ liệu giả; dàn ý slide `docs/slide_outline.md` (slide 1–6 xong, 7–10 chờ số liệu) | Bản sửa `find_images`, chọn zip nhãn, cap trọng số chưa push lên `main` |
| 2 | ✔ Duyệt `selection_summary.csv` (E0–E5 khớp số liệu) | ✔ Xong baseline 60 epoch + eval D_test, mAP=25.19% | ✔ Duyệt & chốt `docs/02_edge_cases.md` (đóng M2) | ✔ Xong `mine,build,review` vòng 1, 6 thư mục E0–E5 đã lên Drive, `spearman=0.7413` | ✔ Sinh & upload PNG baseline | |
| 3 | ✔ Xong `E0_continue` (`mAP=25.05%`) + review 200/200 ảnh (`55.5%` nhiễu nhãn) | ✔ Xong `E1_random` (`mAP=26.16%`, `test_hard=25.95%`) | ✔ Xong `E2_hard100` (`mAP=27.02%`, `test_hard=26.87%`) | ✔ Xong `E3_mix70` (`mAP=26.88%`) & `E5_uncertainty` (`mAP=26.66%`) | ✔ Xong `E4_mix50` (`mAP=26.54%`) | Đủ 6/6 thí nghiệm 40 epochs |
| 4 | ✔ Hoàn tất M4 Vòng 2 Cách A (`26.14%`) & Cách B (`26.34%`), M5 (10 biểu đồ + TIDE + ONNX `67.4 FPS`), M6 (Streamlit 5 tab) trên nhánh `develop` | ⏳ Sẵn sàng hỗ trợ GPU Vòng 2 | ⏳ Phân tích vì sao `E2_hard100` thắng | ✔ Đóng M3: `winner = E2_hard100`, `bootstrap_ci.md` (500 resamples) hoàn tất | ⏳ Cập nhật biểu đồ Vòng 1 & demo với `E2_hard100` | Nhánh `develop` đã đóng M1–M6 sẵn sàng demo |
| 5 | | | | | | |
| 6 | | | | | | |
| 7 | | | | | | |
