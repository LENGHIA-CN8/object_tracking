# P1.3 Object Tracking: SiamFC and Traditional Methods

This project implements an offline single-object tracking pipeline for OTB or a small ImageNet VID subset.
It compares a SiamFC-style tracker with traditional baselines, especially Pyramid Lucas-Kanade optical flow.

## Setup With Conda

```bash
conda env create -f environment.yml
conda activate p13_tracking
```

If the environment already exists:

```bash
conda env update -f environment.yml --prune
conda activate p13_tracking
```

## Quick Demo Without ImageNet VID

Create a synthetic sequence and run the full pipeline:

```bash
python -m src.create_demo_subset --out data/demo_subset --frames 40
python -m src.benchmark --data data/demo_subset --trackers siamfc pyr_lk --out runs/benchmark.csv
python -m src.visualize --run runs/pyr_lk_seq001_synthetic.json --out outputs/pyr_lk_demo.mp4
```

## Download And Prepare OTB

OTB is the recommended dataset for this project because it is a single-object tracking benchmark with one ground-truth bbox per frame.
The original OTB website is no longer available, so `src.download_otb` downloads archived sequence zips from the Wayback Machine using the sequence list maintained at `prosti221/OTB-dataset`.

Small subset for quick experiments:

```bash
python -m src.download_otb --small --out data/raw/OTB
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset --max-frames 150
```

Specific sequences:

```bash
python -m src.download_otb --sequences Basketball Car1 Dog1 Tiger1 Woman --out data/raw/OTB
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset
```

Full OTB100:

```bash
python -m src.download_otb --dataset OTB100 --out data/raw/OTB
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset
```

If the Wayback Machine returns `HTTP Error 429: Too Many Requests`, wait and retry later, or download OTB zips from another mirror and place/extract them under `data/raw/OTB`:

```text
data/raw/OTB/
  Basketball/
    img/
    groundtruth_rect.txt
  Car1/
    img/
    groundtruth_rect.txt
```

Then run:

```bash
python -m src.prepare_otb --otb-root data/raw/OTB --out data/otb_subset
```

Prepared OTB sequence format:

```text
data/otb_subset/Basketball/
  frames/000000.jpg
  frames/000001.jpg
  gt.txt
  meta.json
```

## Prepare A Small ImageNet VID Subset

ImageNet VID is optional. After downloading it through the official ImageNet/ILSVRC access flow, point the script to the root containing `Data/VID` and `Annotations/VID`:

```bash
python -m src.prepare_subset \
  --imagenet-root /path/to/ILSVRC \
  --out data/vid_subset \
  --max-seq 10 \
  --max-frames 120
```

Prepared sequence format:

```text
data/vid_subset/seq001_xxx/
  frames/000000.jpg
  frames/000001.jpg
  gt.txt
  meta.json
```

`gt.txt` stores `x,y,w,h` per frame.

## Run Tracking

Single sequence:

```bash
python -m src.run_tracker --tracker pyr_lk --sequence data/vid_subset/seq001_xxx
python -m src.run_tracker --tracker siamfc --sequence data/vid_subset/seq001_xxx
python -m src.run_tracker --tracker pyr_lk --sequence data/otb_subset/Basketball
```

Benchmark all prepared sequences:

```bash
python -m src.benchmark \
  --data data/otb_subset \
  --trackers siamfc pyr_lk kcf csrt mosse \
  --out runs/benchmark.csv
```

Render a result video:

```bash
python -m src.visualize --run runs/siamfc_seq001_xxx.json --out outputs/siamfc_seq001_xxx.mp4
```

## Recommended Train/Test Split For Fair Benchmark

To avoid evaluating SiamFC on the exact same sequences used for training, split prepared OTB sequences by sequence name:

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

Train SiamFC only on the train split:

```bash
python -m src.train_siamfc \
  --data data/otb_train \
  --epochs 30 \
  --batch-size 16 \
  --pairs-per-epoch 3000
```

Benchmark SiamFC and traditional trackers only on the test split:

```bash
python -m src.benchmark \
  --data data/otb_test \
  --trackers siamfc pyr_lk kcf csrt mosse \
  --out runs/benchmark_otb_test.csv \
  --runs-dir runs
```

After training finishes, you can run a complete fair-evaluation flow (benchmark + plots + videos + report update) with:

```bash
# 1) Benchmark only on held-out test sequences
python -m src.benchmark \
  --data data/otb_test \
  --trackers siamfc pyr_lk \
  --out runs/benchmark_siamfc_pyrlk_otbtest.csv \
  --runs-dir runs

# 2) Generate comparison plots and frame comparisons
python -m src.visualize_comparison \
  --benchmark runs/benchmark_siamfc_pyrlk_otbtest.csv \
  --results-dir runs \
  --data-dir data \
  --output-dir outputs/siamfc_pyrlk_otbtest \
  --trackers siamfc pyr_lk \
  --sequences Car24 Coke Tiger1 Walking

# 3) Generate per-sequence analysis CSV + videos + side-by-side videos
python -m src.analyze_results \
  --results-dir runs \
  --output-dir outputs/siamfc_pyrlk_otbtest \
  --mode all \
  --trackers siamfc pyr_lk \
  --sequences Car24 Coke Dancer Dancer2 Deer Doll Subway Suv Tiger1 Walking \
  --fps 20

# 4) Auto-fill markdown report from benchmark CSV
python -m src.update_report \
  --benchmark runs/benchmark_siamfc_pyrlk_otbtest.csv \
  --report docs/report_template.md \
  --output docs/report_filled_siamfc_pyrlk_otbtest.md \
  --summary \
  --summary-output outputs/siamfc_pyrlk_otbtest/benchmark_summary.md
```

## SiamFC Weights

You can train a small SiamFC model on the prepared OTB subset:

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

For a quick smoke run:

```bash
python -m src.train_siamfc --data data/otb_subset --epochs 1 --batch-size 2 --pairs-per-epoch 20 --channels 16
```

The tracker loads weights in this order:

```text
weights/siamfc.torchscript.pt
weights/siamfc_best.pth
weights/siamfc_last.pth
```

If no file is present, the `siamfc` tracker falls back to normalized template matching.
This keeps the CLI runnable, but for the report you should state clearly whether the run used trained SiamFC weights or the fallback.

OTB is much smaller than ImageNet VID, so this training is suitable for the P1.3 practice report.

## Metrics

The benchmark reports:

- `mean_iou`: average bbox intersection over union.
- `precision_20`: fraction of frames with center error at most 20 pixels.
- `success_auc`: area under the IoU success curve.
- `mean_center_error`: average center-point distance in pixels.
- `fps`: tracking speed excluding first-frame initialization.

## Tests

```bash
python -m unittest discover -s tests
```
