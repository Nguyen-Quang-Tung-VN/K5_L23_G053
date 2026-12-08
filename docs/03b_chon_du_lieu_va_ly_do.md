# Báo cáo chọn và chia dữ liệu — BDD100K

Tạo tự động bởi `pipeline/prepare_data.py` lúc 2026-12-08 16:25. Seed = **42**. Mọi con số dưới đây đọc từ dữ liệu thật đã chạy, không chép tay.

## 1. Nguồn dữ liệu và tiền xử lý

| Tập gốc | File nhãn đã đọc (trong BDD_ROOT) | Định dạng |
|---|---|---|
| BDD train | `bdd100k/labels/det_20/det_train.json` | Detection 2020 (`det_20`) — bản mới nhất |
| BDD val | `bdd100k/labels/det_20/det_val.json` | Detection 2020 (`det_20`) — bản mới nhất |

**10 class mục tiêu** (thứ tự = class id YOLO): 0 `pedestrian`, 1 `rider`, 2 `car`, 3 `truck`, 4 `bus`, 5 `train`, 6 `motorcycle`, 7 `bicycle`, 8 `traffic light`, 9 `traffic sign`.

**Đổi tên class (định dạng nhãn cũ):**

| Alias | Box train | Box val |
|---|---|---|
| `person` → `pedestrian` | 0 | 0 |
| `bike` → `bicycle` | 0 | 0 |
| `motor` → `motorcycle` | 0 | 0 |

**Category bị bỏ qua** (không thuộc 10 class):

| Category | Box train | Box val |
|---|---|---|
| `other person` | 210 | 1 |
| `other vehicle` | 804 | 85 |
| `trailer` | 71 | 2 |

| Lọc box | Train | Val |
|---|---|---|
| Nhãn đọc được (mọi loại) | 1.274.792 | 186.033 |
| Không có `box2d` (làn đường, vùng lái…) → bỏ | 0 | 0 |
| Category ngoài 10 class → bỏ | 1.085 | 88 |
| Cạnh < `min_box_size` = 2 px (sau khi cắt về khung 1280×720) → bỏ | 31 | 0 |
| **Box giữ lại** | **1.273.676** | **185.945** |

**Lọc ảnh** (val = nguồn của D_test):

| Bước | Train | Val |
|---|---|---|
| Frame trong file nhãn | 69.863 | 10.000 |
| Trùng tên → bỏ | 0 | 0 |
| Không có file ảnh trên đĩa → bỏ | 0 | 0 |
| Không còn box nào thuộc 10 class (`drop_empty: true`) → bỏ | 10 | 0 |
| **Ảnh dùng được** | **69.853** | **10.000** |

## 2. Giao thức chia 4 bộ

- **Lấy mẫu phân tầng** theo `timeofday × weather` (25 tầng có trong train). Mỗi tầng được số ảnh tỷ lệ với kích thước của nó; phần lẻ làm tròn theo phương pháp phần dư lớn nhất (largest remainder) nên tổng luôn đúng bằng số yêu cầu. Trong mỗi tầng chọn ngẫu nhiên không hoàn lại.
- **Thứ tự lấy, không hoàn lại:** D_base → D_pool (từ phần còn lại) → D_dev (từ phần còn lại), cùng một bộ sinh số ngẫu nhiên `numpy.default_rng(42)` → chạy lại cho đúng cùng kết quả.
- **D_test** = BDD val chính thức (toàn bộ ảnh dùng được). Nhãn tập test 20k của BDD không công khai nên dùng val làm test.
- Train dùng 32.000 / 69.853 ảnh dùng được; 37.853 ảnh còn lại không dùng.

**Kiểm tra tách rời** (số ảnh trùng tên giữa từng cặp bộ):

| Cặp | Ảnh trùng |
|---|---|
| base ∩ pool | 0 |
| base ∩ dev | 0 |
| base ∩ test | 0 |
| pool ∩ dev | 0 |
| pool ∩ test | 0 |
| dev ∩ test | 0 |

Tổng trùng = **0**. Ba bộ đầu lấy từ BDD train, D_test từ BDD val (hai nguồn tách rời ngay từ gốc).

## 3. Lý do chọn số lượng và định nghĩa lát cắt

| Bộ | Số ảnh | Vai trò | Vì sao con số này |
|---|---|---|---|
| D_base | 10.000 | Train baseline | Đủ để YOLO26s ra baseline tử tế nhưng chưa bão hoà → còn nhiều lỗi để đào. Quá nhỏ thì model sai khắp nơi, "ảnh khó" ≈ ngẫu nhiên; quá lớn thì ít lỗi, tỷ lệ nhãn nhiễu trong tập khó cao. |
| D_pool | 20.000 | Mỏ đào ảnh khó | Đào chỉ là inference nên rẻ. Pool / ngân sách K = 20.000 / 4.000 = **5.0×** → chỉ giữ phần khó nhất, "top khó" mới thật sự sắc. Sau vòng 1 còn 16.000 ảnh cho vòng 2. |
| D_dev | 2.000 | Early stopping, chọn siêu tham số | Đủ ổn định cho early stopping, nhỏ để val mỗi epoch nhanh. Không dùng để chấm điểm cuối. |
| D_test | 10.000 | Chấm điểm cuối | Chấm điểm chỉ là inference → dùng hết val cho số liệu ổn định, so được với công bố. Không bao giờ đào trên tập này. |
| K (`budget_k`) | 4.000 | Số ảnh mỗi thí nghiệm fine-tune | Cố định giữa mọi thí nghiệm (E0–E5) để so công bằng; = 20.0% pool. |

**D_test_hard — lọc theo metadata, không theo lỗi của baseline:**

| Lát cắt trên D_test | Số ảnh | % D_test |
|---|---|---|
| `night` | 3.929 | 39.3% |
| `rain_snow` | 1.507 | 15.1% |
| `has_rare` | 2.017 | 20.2% |
| **D_test_hard** = `night` ∪ `rain_snow` ∪ `has_rare` | **6.201** | **62.0%** |

Nếu lọc D_test_hard theo ảnh baseline làm sai, mọi model sau đó đều "tăng" trên tập này chỉ do hồi quy về trung bình (ảnh bị chọn vì baseline xui, lần sau tự khá hơn) → số liệu bị thổi phồng. Lọc theo metadata (thời điểm, thời tiết, có class hiếm) thì tập cố định trước khi train, như nhau cho mọi model.

## 4. Kiểm chứng phân phối (từ `split_summary.csv`)

|  | base | pool | dev | test |
|---|---|---|---|---|
| Số ảnh | 10.000 | 20.000 | 2.000 | 10.000 |
| % có class hiếm (`has_rare`) | 20.6% | 20.7% | 21.8% | 20.2% |
| Trung bình số vật nhỏ / ảnh (`n_small`) | 10.07 | 10.10 | 10.35 | 10.31 |

**% theo thời điểm (`timeofday`):**

|  | train dùng được | base | pool | dev | test |
|---|---|---|---|---|---|
| `dawn/dusk` | 7.2% | 7.2% | 7.2% | 7.2% | 7.8% |
| `daytime` | 52.6% | 52.6% | 52.6% | 52.5% | 52.6% |
| `night` | 40.0% | 40.0% | 40.0% | 40.1% | 39.3% |
| `undefined` | 0.2% | 0.2% | 0.2% | 0.2% | 0.4% |

**% theo thời tiết (`weather`)** — `rainy`, `snowy` là edge case chính:

|  | train dùng được | base | pool | dev | test |
|---|---|---|---|---|---|
| `clear` | 53.4% | 53.4% | 53.4% | 53.4% | 53.5% |
| `foggy` | 0.2% | 0.2% | 0.2% | 0.2% | 0.1% |
| `overcast` | 12.6% | 12.6% | 12.6% | 12.6% | 12.4% |
| `partly cloudy` | 7.0% | 7.0% | 7.0% | 7.0% | 7.4% |
| `rainy` | 7.3% | 7.3% | 7.3% | 7.2% | 7.4% |
| `snowy` | 7.9% | 7.9% | 8.0% | 8.0% | 7.7% |
| `undefined` | 11.6% | 11.6% | 11.6% | 11.7% | 11.6% |

Độ lệch lớn nhất của tỷ lệ một tầng `timeofday × weather` giữa D_base/D_pool/D_dev và train dùng được: **0.03 điểm %** → ba bộ cùng phân phối với BDD train.

**Số box theo class:**

|  | base | pool | dev | test |
|---|---|---|---|---|
| `pedestrian` | 12.739 | 26.222 | 2.769 | 13.425 |
| `rider` | 648 | 1.315 | 137 | 658 |
| `car` | 99.839 | 201.436 | 20.029 | 102.837 |
| `truck` | 3.898 | 7.956 | 820 | 4.243 |
| `bus` | 1.701 | 3.417 | 368 | 1.660 |
| `train` | 25 | 39 | 5 | 15 |
| `motorcycle` | 406 | 841 | 91 | 460 |
| `bicycle` | 1.047 | 2.024 | 227 | 1.039 |
| `traffic light` | 26.908 | 53.742 | 5.726 | 26.884 |
| `traffic sign` | 34.449 | 68.080 | 6.890 | 34.724 |

Class `train` chỉ có 39 box trong D_pool — quá hiếm để đào hiệu quả. Vẫn báo cáo AP của cả 10 class, nhưng ghi chú riêng và không dùng làm edge case chính.

Class hiếm dùng cho `has_rare`: `rider`, `motorcycle`, `bicycle`, `bus`. Vật nhỏ = box có diện tích < 1024 px² (dưới 32×32, chuẩn COCO).

