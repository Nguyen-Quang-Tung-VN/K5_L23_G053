# 00 — Nhóm trưởng: chuẩn bị trước ngày 1

> Mục tiêu: sáng ngày 1 cả 5 người mở notebook là chạy được ngay, không ai phải chờ ai.
> Làm theo thứ tự. Ước tính tổng ~2 giờ (bước 5 chạy nền).

## Bước 1 — GitHub (10 phút)
- [ ] Repo: https://github.com/Nguyen-Quang-Tung-VN/K5_L23_G053 (code đã push lên `main`).
- [ ] Settings → Collaborators → mời 4 thành viên quyền **Write**.
- [ ] (Khuyên dùng) Settings → Branches → bảo vệ `main`: bắt buộc Pull Request, 1 người duyệt.
- [ ] Kiểm tra repo **Private** nếu muốn giữ kín link dữ liệu trong docs (xem lưu ý cuối trang).

## Bước 2 — Google Drive (15 phút)
- [ ] Dữ liệu gốc BDD100K (đã có, thư mục Drive `BDD100K` của nhóm trưởng — link chỉ gửi qua nhóm chat, không ghi vào repo)
      gồm `bdd100k_images_100k.zip` (5,28 GB), `bdd100k_labels.zip` (180,9 MB), `bdd100k_drivable_maps.zip` (không dùng).
      Chia sẻ cho 4 thành viên (Người xem).
- [ ] **Tải nhãn mới nhất:** `bdd100k_labels.zip` trên Drive là nhãn 2018 (cũ). Mở `notebooks/download_bdd100k.ipynb`
      trên Colab (CPU là đủ, ~10 phút) → tải `bdd100k_det_20_labels.zip` (Detection 2020) vào thư mục `BDD100K`.
- [ ] Tạo thư mục nhóm **K5_L23_G053_shared** trên Drive của cậu, chia sẻ quyền **Người chỉnh sửa** cho 4 người:
```
K5_L23_G053_shared/
├── data/       ← work.zip (dữ liệu đã chia, P4 tạo)
├── runs/       ← model + kết quả mọi thí nghiệm (pipeline tự ghi)
├── figures/    ← biểu đồ
└── slides/     ← slide + video demo
```
- [ ] Nhắc mọi người: mở cả 2 thư mục → *Sắp xếp → Thêm lối tắt* vào **Drive của tôi** (để ở gốc).
      Notebook đọc `/content/drive/MyDrive/BDD100K` và `/content/drive/MyDrive/K5_L23_G053_shared`.

## Bước 3 — Phân công (15 phút)
- [ ] Điền tên vào `docs/10_phan_cong_cong_viec.md` (cột "Tên") → commit/PR.
- [ ] Gợi ý: nhóm trưởng nhận **P4 — Thí nghiệm & đánh giá** (nắm toàn cục: `run_round.py`, chọn winner, `results.csv`).
- [ ] Mỗi người xác nhận có **Colab Pro** còn compute units và đã thử bật được GPU.

## Bước 4 — Kênh liên lạc + nhịp làm việc (5 phút)
- [ ] Tạo nhóm chat (Zalo/Messenger/Discord). Ghim: link repo, link 2 thư mục Drive, link tài liệu kế hoạch.
      Link Drive chỉ nằm trong nhóm chat — **không** commit vào repo (repo đang Public).
- [ ] Chốt giờ: **standup 9:00** (15 phút) và **sync 21:00** (cập nhật số liệu vào `docs/07_nhat_ky_thi_nghiem.md`).
- [ ] Quy tắc: kẹt quá 30 phút → báo nhóm ngay.

## Bước 5 — "Ngày 0": tự chạy chia dữ liệu tối nay (khuyên làm — gỡ nút thắt lớn nhất)
Ngày 1 mọi việc phụ thuộc `work.zip`. Nếu nhóm trưởng tạo trước, sáng mai P2 train baseline được luôn.
- [ ] Mở `notebooks/colab_runner.ipynb` trên Colab (File → Open → GitHub → dán link repo).
- [ ] Chạy ô setup → ô 0 (smoke test) → ô 1 (giải nén + `prepare_data` + zip). ~30 phút.
- [ ] Đọc `data_selection_report.md` (ô 1 hiển thị sẵn): base 10.000 / pool 20.000 / dev 2.000 / test ~10.000; tỷ lệ night ~40% ở mọi bộ; tổng trùng = 0; nhãn là `det_20`.
- [ ] Tải `K5_L23_G053_shared/data/03b_chon_du_lieu_va_ly_do.md` về, commit vào `docs/` (bản báo cáo dùng cho thuyết trình).
- [ ] Nếu báo lỗi không tìm thấy nhãn: chạy `!find /content/raw -maxdepth 4 -type d` và gửi kết quả vào nhóm
      (code tự nhận 3 định dạng nhãn BDD: `det_20`, `bdd100k_labels_images_*.json`, `labels/100k/{train,val}/*.json`).

## Bước 6 — Họp khởi động ngày 1, 9:00 (30 phút)
1. Mục tiêu + 3 câu hỏi nghiên cứu (`docs/01`) — 5 phút
2. Đi qua sơ đồ vòng lặp (`docs/05`) và ma trận thí nghiệm E0–E5 (`docs/04`) — 10 phút
3. Phân vai + việc ngày 1 của từng người (`docs/10`) — 5 phút
4. Quy tắc làm việc (`docs/11`): Git, Drive, không đào trên test, E1 bắt buộc, mọi thay đổi qua config — 5 phút
5. Mốc quyết định: cuối ngày 2 chốt edge case · cuối ngày 4 chốt cấu hình thắng · ngày 6 đóng băng số liệu — 5 phút

## Việc của nhóm trưởng mỗi ngày
- 9:00 standup: hôm qua / hôm nay / vướng gì. Cập nhật cột trạng thái trong `docs/10`.
- Duyệt và merge Pull Request (ưu tiên PR đang chặn người khác).
- Theo dõi compute units và GPU của cả nhóm; chia lại việc nếu ai đó hết quota.
- 21:00: kiểm tra `runs/results.csv` + `docs/07` đã cập nhật.
- Giữ phạm vi: ngày 6–7 **không thêm thí nghiệm mới**.

## Lưu ý
- Repo đang **Public**: không commit link Drive, dữ liệu, hay thông tin cá nhân. Chia sẻ thư mục Drive
  cho đúng 4 thành viên thay vì "bất kỳ ai có link". Giấy phép BDD100K không cho phát tán lại dữ liệu.
