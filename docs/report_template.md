# P1.3: Theo Dõi Đối Tượng (Single Object Tracking)

## 1. Mục Tiêu

Bài thực hành xây dựng và so sánh các hệ thống theo dõi một đối tượng trong video khi biết bounding box ở frame đầu.
Hệ thống so sánh phương pháp học sâu hiện đại (SiamFC) với các phương pháp theo dõi truyền thống (KCF, CSRT, MOSSE, Pyramid LK).
Mục đích là hiểu rõ ưu nhược điểm của từng phương pháp trong các tình huống khác nhau.

## 2. Cơ Sở Lý Thuyết

### 2.1 SiamFC - Siamese Fully-Convolutional Network

**Nguyên lý:**

- SiamFC sử dụng kiến trúc Siamese Networks với hai nhánh mạng chia sẻ trọng số (weight sharing)
- Nhánh thứ nhất trích đặc trưng từ ảnh mẫu (template) - frame đầu tiên chứa đối tượng
- Nhánh thứ hai trích đặc trưng từ vùng tìm kiếm (search region) - một vùng lớn hơn ở frame hiện tại
- Vị trí đối tượng được xác định bằng **bản đồ tương quan 2D** (cross-correlation map) giữa hai đặc trưng
- Điểm có giá trị tương quan cao nhất trong bản đồ chỉ vị trí của đối tượng ở frame mới

**Huấn luyện:**

- Trong project này, SiamFC được huấn luyện trên subset của OTB với dữ liệu hạn chế
- **Lưu ý quan trọng:** Đây là huấn luyện quy mô nhỏ (small-scale training), không phải huấn luyện đầy đủ trên ImageNet VID như trong paper gốc
- Loss function: hàm mất logistic trên bản đồ tương quan
- Optimizer: SGD với learning rate điều chỉnh

**Ưu điểm:**

- Chính xác cao nhờ học được đặc trưng phân biệt từ dữ liệu huấn luyện
- Có khả năng tổng quát hóa tốt với các đối tượng khác

**Nhược điểm:**

- Cần dữ liệu huấn luyện lớn, thời gian huấn luyện dài
- Phụ thuộc vào chất lượng dữ liệu huấn luyện

### 2.2 Pyramid Lucas-Kanade (Pyr-LK)

**Nguyên lý:**

- Phương pháp optical flow truyền thống dựa trên giả định chuyển động nhỏ (small motion assumption)
- Thuật toán:
  1. Chọn các điểm đặc trưng (corner points) trong bounding box khởi tạo
  2. Theo dõi chuyển động của từng điểm qua các tầng tháp ảnh (image pyramid) từ coarse-to-fine
  3. Lọc outliers dựa trên độ tin cậy của quá trình theo dõi
  4. Cập nhật bounding box dựa trên chuyển động trung vị của các điểm

**Ưu điểm:**

- Rất nhanh, thích hợp cho real-time tracking
- Không cần huấn luyện
- Hoạt động tốt với chuyển động affine đơn giản

**Nhược điểm:**

- Không xử lý tốt chuyển động lớn
- Dễ mất dấu nếu chuyển động quá lớn hoặc quá nhanh
- Không tính toán được thay đổi hình dạng đối tượng

### 2.3 KCF - Kernelized Correlation Filter

**Nguyên lý:**

- Phương pháp dựa trên correlation filter
- Sử dụng kernel trick để xử lý dữ liệu non-linear
- Tìm kiếm một bộ lọc tối ưu để tương quan với ảnh nền tối đa
- Huấn luyện online: cập nhật bộ lọc từng frame để thích ứng với thay đổi đối tượng

**Ưu điểm:**

- Cân bằng tốt giữa tốc độ và độ chính xác
- Huấn luyện trực tuyến cho phép thích ứng với thay đổi đối tượng
- Không cần tập dữ liệu huấn luyện offline
- Tốc độ cao (~300 FPS)

**Nhược điểm:**

- Có thể mất dấu đối tượng trong các tình huống phức tạp
- Không xử lý tốt thay đổi hình dạng lớn

### 2.4 CSRT - Discriminative Correlation Filters with Weighted Convolution Operators

**Nguyên lý:**

- Phiên bản cải tiến của KCF
- Sử dụng spatial regularization để phân biệt giữa nền và đối tượng
- Áp dụng weighted correlation filter
- Huấn luyện online với regularization

**Ưu điểm:**

- Độ chính xác cao hơn KCF nhờ spatial regularization
- Xử lý tốt hơn biến dạng đối tượng
- Có khả năng thích ứng online

**Nhược điểm:**

- Chậm hơn KCF (~40 FPS)
- Vẫn có hạn chế so với deep learning methods

### 2.5 MOSSE - Minimum Output Sum of Squared Error

**Nguyên lý:**

- Phương pháp correlation filter đơn giản nhất
- Tìm bộ lọc tối ưu hóa min(SSD) trong miền tần số
- Huấn luyện trực tuyến với response map

**Ưu điểm:**

- Rất nhanh (~500+ FPS)
- Đơn giản, dễ triển khai
- Ít yêu cầu tài nguyên tính toán

**Nhược điểm:**

- Độ chính xác thấp nhất so với các phương pháp khác
- Dễ bị lẫn nền

## 3. Dữ Liệu

### 3.1 OTB Dataset

**Đặc tính:**

- OTB (Object Tracking Benchmark) là một benchmark tiêu chuẩn cho single-object tracking
- Mỗi sequence gồm một chuỗi khung hình từ video và bounding box ground-truth cho từng frame
- Chứa các thách thức thực tế: occlusion (che khuất), scale variation (thay đổi tỉ lệ), motion blur, deformation (biến dạng), v.v.

**Sequences sử dụng:**

```
OTB Sequences:
- Basketball: Chuyển động nhanh, thay đổi tỉ lệ
- Biker: Occlusion, chuyển động ngoài plan
- Bird1: Chuyển động nhanh, vật tư nhỏ
- Car1: Che khuất, thay đổi tỉ lệ
- CarScale: Thay đổi tỉ lệ lớn
- Dog1: Occlusion, chuyển động phức tạp
- Jogging: Che khuất, chuyển động nhanh
- Tiger1: Biến dạng, occlusion
- Walking2: Chuyển động liên tục, occlusion
- Woman: Biến dạng, thay đổi tỉ lệ
+ seq001_synthetic: Sequence tổng hợp để kiểm tra nhanh
```

## 4. Thực Nghiệm

### 4.1 Thiết lập

**Môi trường:**

- Python 3.8+
- PyTorch hoặc sử dụng weight đã huấn luyện
- OpenCV 4.x cho các tracker truyền thống
- NumPy, Pandas cho xử lý dữ liệu

**Quy trình:**

1. Mỗi tracker chạy từ cùng bounding box khởi tạo (ground-truth) ở frame đầu
2. Theo dõi đối tượng qua toàn bộ sequence mà không can thiệp
3. Ghi lại bounding box dự đoán cho mỗi frame

**Các tracker kiểm tra:**

- SiamFC (Deep Learning)
- Pyramid Lucas-Kanade (Traditional - Optical Flow)
- KCF (Traditional - Correlation Filter)
- CSRT (Traditional - Correlation Filter, improved)
- MOSSE (Traditional - Correlation Filter, simple)

### 4.2 Metrics (Chỉ số đánh giá)

Sử dụng các metric tiêu chuẩn từ OTB:

| Metric             | Công thức                                                          | Ý nghĩa                                                                 |
| ------------------ | ------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| **Mean IoU**       | $\text{IoU} = \frac{\text{Area of Overlap}}{\text{Area of Union}}$ | Trung bình độ trùng khớp giữa bbox dự đoán và ground-truth, range [0,1] |
| **Precision@20px** | % frames với center error ≤ 20 pixels                              | Tỷ lệ frames có sai số tâm ≤ 20 pixel                                   |
| **Success AUC**    | Area under curve của success plot                                  | Diện tích dưới đường cong Success (tích hợp trên tất cả ngưỡng IoU)     |
| **Center Error**   | Euclidean distance giữa tâm dự đoán và ground-truth                | Sai số khoảng cách tâm tính theo pixel                                  |
| **FPS**            | Frames per second                                                  | Tốc độ xử lý (frame/giây)                                               |

## 5. Kết Quả

### 5.1 Bảng kết quả tổng hợp

**Bảng 1: Kết quả trung bình trên tất cả OTB sequences**

| Tracker    | Mean IoU | Precision@20 | Success AUC | Mean Center Error | FPS |
| ---------- | -------: | -----------: | ----------: | ----------------: | --: |
| SiamFC     |          |              |             |                   |     |
| Pyramid LK |          |              |             |                   |     |
| KCF        |          |              |             |                   |     |
| CSRT       |          |              |             |                   |     |
| MOSSE      |          |              |             |                   |     |

### 5.2 Kết quả chi tiết theo từng sequence

**Bảng 2: Kết quả theo từng sequence (ví dụ)**

| Sequence   | Tracker | Mean IoU | Precision@20 | Success AUC | Center Error | FPS |
| ---------- | ------- | -------: | -----------: | ----------: | -----------: | --: |
| Basketball | SiamFC  |          |              |             |              |     |
| Basketball | CSRT    |          |              |             |              |     |
| Basketball | KCF     |          |              |             |              |     |
| ...        | ...     |      ... |          ... |         ... |          ... | ... |

### 5.3 Phân tích theo thách thức

**Bảng 3: Hiệu suất theo loại thách thức**

| Thách Thức          | SiamFC | Pyr-LK | KCF | CSRT | MOSSE |
| ------------------- | -----: | -----: | --: | ---: | ----: |
| Occlusion           |      - |      - |   - |    - |     - |
| Scale Variation     |      - |      - |   - |    - |     - |
| Deformation         |      - |      - |   - |    - |     - |
| Fast Motion         |      - |      - |   - |    - |     - |
| Illumination Change |      - |      - |   - |    - |     - |

**Ghi chú:** Giá trị Mean IoU cho từng loại thách thức

### 5.4 Biểu đồ so sánh

_[Chèn biểu đồ cột so sánh các tracker trên các metric khác nhau]_

_[Chèn biểu đồ Success Plot - đường cong tỷ lệ thành công vs ngưỡng IoU]_

_[Chèn biểu đồ Precision Plot - tỷ lệ chính xác vs sai số tâm]_

## 6. Trực Quan Hóa Kết Quả

### 6.1 Video Tracking

Sử dụng script visualization để tạo video cho từng tracker:

```bash
# Trực quan hóa kết quả SiamFC cho sequence Basketball
python -m src.visualize \
    --run runs/siamfc_Basketball.json \
    --out outputs/siamfc_Basketball.mp4

# Trực quan hóa kết quả CSRT cho sequence Basketball
python -m src.visualize \
    --run runs/csrt_Basketball.json \
    --out outputs/csrt_Basketball.mp4
```

### 6.2 So sánh Bounding Box Frame-by-Frame

Tạo các hình ảnh so sánh bounding box từ các tracker khác nhau trên cùng một frame:

```bash
# Chạy script để tạo ảnh so sánh
python src/compare_trackers.py \
    --sequences Basketball Jogging \
    --output outputs/comparisons
```

## 7. Nhận Xét và Phân Tích

### 7.1 Hiệu suất tổng thể

- **Tracker tốt nhất về độ chính xác:** ...
- **Tracker tốt nhất về tốc độ:** ...
- **Cân bằng tốt nhất (Accuracy vs Speed):** ...

### 7.2 Phân tích các trường hợp thành công

**Khi nào SiamFC hoạt động tốt:**

- ...

**Khi nào CSRT/KCF hoạt động tốt:**

- ...

**Khi nào Pyr-LK hoạt động tốt:**

- ...

### 7.3 Phân tích các trường hợp thất bại

**Occlusion (Che khuất):**

- SiamFC: ... (giải thích)
- CSRT: ... (giải thích)
- Pyr-LK: ... (giải thích)

**Scale Variation (Thay đổi tỉ lệ):**

- SiamFC: ... (giải thích)
- CSRT: ... (giải thích)
- Pyr-LK: ... (giải thích)

**Fast Motion (Chuyển động nhanh):**

- SiamFC: ... (giải thích)
- CSRT: ... (giải thích)
- Pyr-LK: ... (giải thích)

**Deformation (Biến dạng):**

- SiamFC: ... (giải thích)
- CSRT: ... (giải thích)
- Pyr-LK: ... (giải thích)

**Background Clutter (Nền giống đối tượng):**

- SiamFC: ... (giải thích)
- CSRT: ... (giải thích)
- Pyr-LK: ... (giải thích)

### 7.4 Nhận xét định tính

Dựa trên video tracking và frame-by-frame analysis, mô tả những quan sát:

- Hành vi khác nhau của các tracker trong các tình huống khác nhau
- Những frame quan trọng mà tracker thất bại
- Khuôn mặt mạnh và yếu của từng phương pháp

## 8. Kết Luận

### 8.1 Tóm tắt chính

Dựa trên kết quả thực nghiệm:

1. **Tracker nào chính xác hơn:** ...
2. **Tracker nào nhanh hơn:** ...
3. **Phương pháp deep learning vs truyền thống:** ...

### 8.2 Điều kiện áp dụng

- SiamFC nên được sử dụng khi:
  - Có dữ liệu huấn luyện phù hợp
  - Cần độ chính xác cao
  - Tốc độ không phải ưu tiên hàng đầu
- CSRT/KCF nên được sử dụng khi:
  - Cần real-time performance
  - Không có dữ liệu huấn luyện sẵn
  - Muốn giải pháp đơn giản và ổn định
- Pyr-LK nên được sử dụng khi:
  - Cần tốc độ cực nhanh
  - Chuyển động đối tượng nhỏ
  - Không có yêu cầu accuracy cao

### 8.3 Hướng phát triển

- Kết hợp các phương pháp (ensemble tracking)
- Sử dụng pre-trained SiamFC từ các model zoo lớn (ImageNet VID, COCO)
- Áp dụng tracking thích ứng (adaptive tracking)
- Xử lý các challenge khó hơn (multiple objects, long-term tracking)
