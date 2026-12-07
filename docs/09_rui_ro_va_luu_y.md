# 09 — Rủi ro và lưu ý

| Rủi ro | Hậu quả | Cách tránh |
|---|---|---|
| Đào hard example trên D_test | Rò rỉ dữ liệu, số liệu vô giá trị | Code chỉ đào trên `pool`. Không bao giờ đổi. |
| D_test_hard lọc theo lỗi baseline | Mọi model đều "tăng" (hồi quy về trung bình) | Lọc theo metadata (`test_hard_union`) |
| Không có E1_random | Không chứng minh được hard mining có tác dụng | E1 là bắt buộc |
| Nhãn nhiễu trong tập hard | Fine-tune học nhãn sai | `review.py` + ghi tỷ lệ nhiễu; có thể loại ảnh nhãn sai |
| Catastrophic forgetting | mAP ban ngày tụt | Trộn ảnh dễ (E3/E4), lr thấp |
| `optimizer: auto` | Ultralytics bỏ qua lr0 → fine-tune lr quá cao | Đặt `SGD` rõ ràng |
| Khác imgsz/epoch giữa thí nghiệm | So sánh không công bằng | Mọi thứ trong config, chỉ đổi dữ liệu |
| Colab ngắt | Mất giờ train | `--resume`, `runs/` trên Drive |
| Ghi đè `results.csv` khi chạy song song | Mất số liệu | Mỗi eval ghi file riêng, `results.csv` tự gom |
| Class `train` AP≈0 | Kéo mAP mọi model như nhau | Vẫn báo cáo 10 class, ghi chú riêng |
| Sương mù quá ít ảnh | Kết luận không đáng tin | Không dùng làm lát cắt chính |
| Hết thời gian | Thiếu demo | Ngày 6–7 chỉ làm demo/báo cáo, không thêm thí nghiệm |

## Kiểm tra trước khi báo cáo
- [ ] 4 bộ tách rời (prepare_data in ra kiểm tra giao nhau = 0)
- [ ] Mọi thí nghiệm cùng `budget_k`, imgsz, epoch, seed
- [ ] Có E0, E1 trong mọi biểu đồ
- [ ] Ghi tỷ lệ nhãn nhiễu
- [ ] Số liệu lấy từ `runs/results.csv`, không chép tay
