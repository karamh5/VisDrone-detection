<p align="center"><img src="assets/banner.svg" alt="VISDRONE" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-5aa9ff?style=for-the-badge&logo=python&logoColor=0b0d10&labelColor=14181d" alt="Python">
  <img src="https://img.shields.io/badge/YOLO-5aa9ff?style=for-the-badge&logo=ultralytics&logoColor=0b0d10&labelColor=14181d" alt="YOLO">
  <img src="https://img.shields.io/badge/PyTorch-5aa9ff?style=for-the-badge&logo=pytorch&logoColor=0b0d10&labelColor=14181d" alt="PyTorch">
</p>

<h3 align="center">Training dynamics, controlled experiments and a YOLO11 versus YOLOv8 comparison on VisDrone-DET.</h3>

<p align="center"><img src="figures/comparison.png" alt="Results overview" width="80%"></p>

This repo trains a modern YOLO detector on VisDrone-DET (small, dense, real-world drone objects), analyses its loss curves, runs a controlled experiment and a regularisation improvement cycle, and compares YOLO11 against YOLOv8.

## 1. Objective
Understand the YOLO detection pipeline, fine-tune YOLO11, diagnose over/underfitting from training vs validation loss, and quantify the effect of model size, regularisation and YOLO version.

## 2. Setup
| Item | Value |
|---|---|
| Dataset | VisDrone2019-DET (10 classes, 6,471 train / 548 val images), downloaded automatically by Ultralytics (`VisDrone.yaml`) |
| Framework | Ultralytics (YOLO11 / YOLOv8), PyTorch |
| Training budget | All 6,471 train images (`fraction=1.0`), 30 epochs, batch 16, imgsz 640, seed 0, single NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) |
| Metrics | Precision, Recall, mAP50, mAP50-95 on the full validation set (`best.pt`), inference ms/img |

## 3. How the pipeline works
1. `VisDrone.yaml` downloads the images and converts VisDrone annotations to YOLO format (class, x, y, w, h normalised).
2. YOLO11 = backbone (C3k2 blocks + SPPF + C2PSA attention) -> neck (multi-scale feature fusion, P3/P4/P5) -> decoupled anchor-free head. Small objects are detected on the high-resolution P3 map (stride 8).
3. Loss = box loss (CIoU) + class loss (BCE) + DFL (distribution focal loss for box edges). We report their sum as "total loss".
4. `src/run_experiments.py` trains each configuration

## 4. Experiments
| Run | Change from baseline | Purpose |
|---|---|---|
| `baseline` | YOLO11n, imgsz 640 | Part I |
| `size_s` | YOLO11s (more parameters) | Part III: capacity |
| `regularized` | cosine LR, weight decay 0.002 (4x), scale 0.7, mixup 0.1, hsv_s 0.8 | Part IV: overfitting control |
| `yolov8n` | YOLOv8n | Part V: version comparison |

## Results (YOLO11, VisDrone-DET, 100% of train images, 30 epochs, imgsz 640, seed 0)

### Part I - Baseline

| Run | Weights | Params (M) | Precision | Recall | mAP50 | mAP50-95 | Infer ms/img | Train min |
|---|---|---|---|---|---|---|---|---|
| baseline | yolo11n.pt | 2.61 | 0.416 | 0.318 | 0.292 | 0.164 | 2.11 | 30.4 |

![baseline loss](figures/baseline_loss_curves.png)
![baseline metrics](figures/baseline_metrics.png)
![confusion matrix](figures/baseline_confusion_matrix.png)
![PR curve](figures/baseline_pr_curve.png)

### Part II - Loss-curve and fitting analysis

Final-epoch train total loss = 3.352, validation total loss = 3.490 (val/train ratio 1.04).
**Diagnosis: close to converged (validation loss flat, no overfitting), though mAP50 is still creeping up.**

*Dataset size.* Training uses 100% of VisDrone-DET (about 6471 images) with many tiny, densely packed objects. Here the val/train loss ratio is 1.04, so the model is not memorising the training set at 30 epochs. Validation loss can sit at or below training loss because the training loss is averaged over the epoch while the weights are still improving, and it is measured on augmented images (mosaic, scale, colour jitter) that are harder than the clean validation images. *Model capacity.* YOLO11n has 2.61 M parameters. Validation loss has flattened and the train/validation gap is small, so there is no overfitting at 30 epochs. mAP50 is still rising slightly (about +0.0015 per epoch), so a longer schedule would likely add a little. The size experiment below tests whether capacity is the main bottleneck.

### Part III - Controlled experiment: model capacity

| Run | Weights | Params (M) | Precision | Recall | mAP50 | mAP50-95 | Infer ms/img | Train min |
|---|---|---|---|---|---|---|---|---|
| baseline | yolo11n.pt | 2.61 | 0.416 | 0.318 | 0.292 | 0.164 | 2.11 | 30.4 |
| size_s | yolo11s.pt | 9.43 | 0.503 | 0.384 | 0.374 | 0.218 | 5.34 | 97.3 |

Changing YOLO11n to YOLO11s (2.61 M -> 9.43 M parameters) changed mAP50 by +0.082 (0.292 -> 0.374) and inference time from 2.11 to 5.34 ms/img. The gain indicates the baseline is capacity-limited on small objects, at the cost of speed.

### Part IV - Improvement cycle: regularisation

**Baseline** -> **Experimental settings** identical except -> **Controlled modification**: `{'cos_lr': True, 'weight_decay': 0.002, 'scale': 0.7, 'mixup': 0.1, 'hsv_s': 0.8, 'fliplr': 0.5}` (cosine LR decay, 4x weight decay, stronger scale/colour augmentation, mixup 0.1). Rationale: the baseline diagnosis in Part II was 'approximately converged (validation loss flat)'. Because the baseline shows no overfitting, this cycle tests the opposite hypothesis: that overfitting control helps even without a visible train/validation gap. It is expected to help little if the model is limited by capacity or training length; capacity is tested separately in Part III.

| Run | Weights | Params (M) | Precision | Recall | mAP50 | mAP50-95 | Infer ms/img | Train min |
|---|---|---|---|---|---|---|---|---|
| baseline | yolo11n.pt | 2.61 | 0.416 | 0.318 | 0.292 | 0.164 | 2.11 | 30.4 |
| regularized | yolo11n.pt | 2.61 | 0.412 | 0.314 | 0.287 | 0.161 | 2.6 | 71.7 |

**Evaluation / analysis**: mAP50 0.292 -> 0.287 (-0.005); val/train loss ratio 1.04 -> 1.02; diagnosis now: approximately converged (validation loss flat). **Conclusion**: regularisation gave no measurable benefit (the -0.005 mAP50 change is within single-seed noise, and the final-epoch validation in the training log shows the same tie), so it is not kept.

### Part V - Multi-version comparison (YOLO11n vs YOLOv8n)

| Run | Weights | Params (M) | Precision | Recall | mAP50 | mAP50-95 | Infer ms/img | Train min |
|---|---|---|---|---|---|---|---|---|
| baseline | yolo11n.pt | 2.61 | 0.416 | 0.318 | 0.292 | 0.164 | 2.11 | 30.4 |
| yolov8n | yolov8n.pt | 3.14 | 0.428 | 0.306 | 0.287 | 0.158 | 3.04 | 67.3 |

YOLOv8n reaches mAP50 0.287 vs 0.292 for YOLO11n (a difference within single-seed noise), with 3.14 M vs 2.61 M parameters. YOLO11n is therefore at least as accurate with about 17% fewer parameters. The inference times (3.04 vs 2.11 ms/img) are indicative only, see the timing note.

### All runs

| Run | Weights | Params (M) | Precision | Recall | mAP50 | mAP50-95 | Infer ms/img | Train min |
|---|---|---|---|---|---|---|---|---|
| baseline | yolo11n.pt | 2.61 | 0.416 | 0.318 | 0.292 | 0.164 | 2.11 | 30.4 |
| size_s | yolo11s.pt | 9.43 | 0.503 | 0.384 | 0.374 | 0.218 | 5.34 | 97.3 |
| regularized | yolo11n.pt | 2.61 | 0.412 | 0.314 | 0.287 | 0.161 | 2.6 | 71.7 |
| yolov8n | yolov8n.pt | 3.14 | 0.428 | 0.306 | 0.287 | 0.158 | 3.04 | 67.3 |

*Note on the last two columns:* Models of identical size can differ more than their architecture explains (baseline vs regularized, same model: 30.4 vs 71.7 training minutes, 2.11 vs 2.6 ms/img), and the first run may include one-off start-up work (dataset caching, weight download).


![comparison](figures/comparison.png)


## 5. Reproduce
```bash
pip install ultralytics
python src/run_experiments.py      # trains all 4 runs (several hours in total on an RTX 3060 laptop GPU; budget set at the top of the script)
python src/analyze.py              # figures + results/RESULTS.md
python src/build_readme.py         # rebuilds this README
```
