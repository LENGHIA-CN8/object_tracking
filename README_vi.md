# P1.3 Theo Dõi Đối Tượng: SiamFC và Các Phương Pháp Truyền Thống

Project này triển khai pipeline theo dõi một đối tượng (offline) cho OTB hoặc một tập con nhỏ của ImageNet VID.
Mục tiêu là so sánh tracker kiểu SiamFC với các baseline truyền thống, đặc biệt là Pyramid Lucas-Kanade (optical flow).

## Cài Đặt Bằng Conda

```bash
conda env create -f environment.yml
conda activate p13_tracking
```

Nếu môi trường đã tồn tại:

```bash
conda env update -f environment.yml --prune
conda activate p13_tracking
```

## Demo Nhanh Không Cần ImageNet VID

Tạo sequence tổng hợp và chạy pipeline:

```bash
python -m src.create_demo_subset --out data/demo_subset --frames 40
python -m src.benchmark --data data/demo_subset --trackers siamfc pyr_lk --out runs/benchmark.csv
python -m src.visualize --run runs/pyr_lk_seq001_synthetic.json --out outputs/pyr_lk_demo.mp4
```

## Tải Và Chuẩn Bị OTB

OTB là dataset khuyến nghị cho project này vì là benchmark theo dõi một đối tượng với một bbox ground-truth cho mỗi frame.
Website OTB gốc không còn hoạt động, nên `src.download_otb` sẽ tải các file zip sequence đã lưu trên Wayback Machine bằng danh sách sequence của `prosti221/OTB-dataset`.

Tập nhỏ để thử nhanh:

```bash
python -m src.download_otb --small --out data/raw/OTB
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset --max-frames 150
```

Tải sequence cụ thể:

```bash
python -m src.download_otb --sequences Basketball Car1 Dog1 Tiger1 Woman --out data/raw/OTB
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset
```

Toàn bộ OTB100:

```bash
python -m src.download_otb --dataset OTB100 --out data/raw/OTB
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset
```

Nếu Wayback trả về lỗi `HTTP Error 429: Too Many Requests`, hãy chờ và thử lại sau, hoặc tải zip OTB từ nguồn khác rồi đặt/giải nén vào `data/raw/OTB`:

```text
data/raw/OTB/
  Basketball/
    img/
    groundtruth_rect.txt
  Car1/
    img/
    groundtruth_rect.txt
```

Sau đó chạy:

```bash
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset
```

Định dạng sequence OTB sau khi chuẩn bị:

```text
data/otb_subset/Basketball/
  frames/000000.jpg
  frames/000001.jpg
  gt.txt
  meta.json
```

## Chuẩn Bị Tập Con Nhỏ ImageNet VID

ImageNet VID là tùy chọn. Sau khi tải theo luồng chính thức của ImageNet/ILSVRC, trỏ script tới thư mục gốc chứa `Data/VID` và `Annotations/VID`:

```bash
python -m src.prepare_subset \
  --imagenet-root /path/to/ILSVRC \
  --out data/vid_subset \
  --max-seq 10 \
  --max-frames 120
```

Định dạng sequence sau khi chuẩn bị:

```text
data/vid_subset/seq001_xxx/
  frames/000000.jpg
  frames/000001.jpg
  gt.txt
  meta.json
```

`gt.txt` lưu mỗi dòng theo định dạng `x,y,w,h`.

## Chạy Tracking

Một sequence:

```bash
python -m src.run_tracker --tracker pyr_lk --sequence data/vid_subset/seq001_xxx
python -m src.run_tracker --tracker siamfc --sequence data/vid_subset/seq001_xxx
python -m src.run_tracker --tracker pyr_lk --sequence data/otb_subset/Basketball
```

Benchmark toàn bộ sequence đã chuẩn bị:

```bash
python -m src.benchmark \
  --data data/otb_subset \
  --trackers siamfc pyr_lk kcf csrt mosse \
  --out runs/benchmark.csv
```

Xuất video kết quả:

```bash
python -m src.visualize --run runs/siamfc_seq001_xxx.json --out outputs/siamfc_seq001_xxx.mp4
```

## Khuyến Nghị Tách Train/Test Để Benchmark Công Bằng

Để tránh đánh giá SiamFC trên đúng các sequence đã dùng để train, hãy tách OTB đã chuẩn bị theo tên sequence:

```bash
python -m src.split_dataset \
  --source data/otb_full \
  --train-out data/otb_train \
  --test-out data/otb_test \
  --train-ratio 0.8 \
  --seed 13 \
  --copy-mode copy \
  --manifest data/otb_split_manifest.json
```

Train SiamFC chỉ trên train split:

```bash
python -m src.train_siamfc \
  --data data/otb_train \
  --epochs 30 \
  --batch-size 16 \
  --pairs-per-epoch 3000
```

Benchmark SiamFC và tracker truyền thống chỉ trên test split:

```bash
python -m src.benchmark \
  --data data/otb_test \
  --trackers siamfc pyr_lk kcf csrt mosse \
  --out runs/benchmark_otb_test.csv \
  --runs-dir runs
```

## Trọng Số SiamFC

Bạn có thể train một model SiamFC nhỏ trên OTB subset:

```bash
python -m src.train_siamfc \
  --data data/otb_subset \
  --epochs 5 \
  --batch-size 8 \
  --pairs-per-epoch 1000 \
  --out weights/siamfc_last.pth \
  --best-out weights/siamfc_best.pth \
  --export weights/siamfc.torchscript.pt
```

Smoke run nhanh:

```bash
python -m src.train_siamfc --data data/otb_subset --epochs 1 --batch-size 2 --pairs-per-epoch 20 --channels 16
```

Tracker sẽ nạp trọng số theo thứ tự:

```text
weights/siamfc.torchscript.pt
weights/siamfc_best.pth
weights/siamfc_last.pth
```

Nếu không có file trọng số nào, tracker `siamfc` sẽ fallback sang normalized template matching.
Điều này giúp CLI vẫn chạy được, nhưng trong báo cáo bạn nên ghi rõ run đó dùng trọng số SiamFC đã train hay chế độ fallback.

OTB nhỏ hơn nhiều so với ImageNet VID, vì vậy cấu hình train này phù hợp cho báo cáo thực hành P1.3.

## Metrics

Benchmark trả về các chỉ số:

- `mean_iou`: IoU trung bình giữa bbox dự đoán và ground-truth.
- `precision_20`: tỉ lệ frame có center error không quá 20 pixel.
- `success_auc`: diện tích dưới đường cong success theo IoU.
- `mean_center_error`: sai số tâm trung bình (pixel).
- `fps`: tốc độ tracking, không tính bước khởi tạo frame đầu.

## Chạy Test

```bash
python -m unittest discover -s tests
```
