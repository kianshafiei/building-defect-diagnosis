# Day 3–4 completion report

Completed 15 December 2026. Training ran on 12 December 2026.

Repository: https://github.com/kianshafiei/building-defect-diagnosis

## Outcome

The complete download → preparation → CPU training → MLflow tracking → held-out evaluation
→ checkpoint inference pipeline works. Model quality is weak: the validation-selected
weighted BCE+Dice+flip configuration scored **0.0759 test mIoU** and
**0.1296 macro Dice**. Crack and exposed-rebar IoU are both zero.
This is a reproducible non-commercial research experiment, not a reliable defect-diagnosis tool.

## What was built

- U-Net with ImageNet MobileNetV2, reduced decoder widths 128/64/32/16/8, CPU and 384 × 384 images.
- Six independent channels preserve overlapping dacl10k labels: Crack, Spalling,
  Efflorescence, Rust, Wetspot and ExposedRebars.
- Versioned download script, seed-42 class-coverage subset: 360 train, 72 internal validation,
  72 internal held-out test. Train/validation use disjoint official training images; test
  uses official public validation images. Exact image hashes do not overlap across splits.
- Three predeclared configurations, eight epochs each, batch size four and four CPU threads.
  Checkpoints are selected only on validation mIoU at the fixed 0.5 threshold.
- MLflow logs params, source snapshots, installed packages, per-class epoch and final metrics,
  timing, confusion counts, weights, and local sample/failure overlays.
- Inference returns original-size masks, defect labels, image-area percentages and uncalibrated
  confidence. Docker runs as UID 10001. CI runs lint, tests and a dataset-file audit.

## Measured MLflow comparison

| Configuration | Selected val mIoU | Test mIoU | Test Dice | Precision | Recall | Training s | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|
| bce | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 943.29 | 978.91 |
| bce_dice | 0.0472 | 0.0490 | 0.0758 | 0.1038 | 0.0676 | 929.54 | 956.84 |
| weighted_bce_dice_flip | 0.0694 | 0.0759 | 0.1296 | 0.0903 | 0.2972 | 1080.93 | 1107.06 |

Selected by validation only: `weighted_bce_dice_flip` (`625c9cb3053d4506ab9a181ee1f2268d`).

| Class | Test IoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|
| Crack | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Spalling | 0.0556 | 0.1053 | 0.0602 | 0.4178 |
| Efflorescence | 0.0626 | 0.1179 | 0.0666 | 0.5154 |
| Rust | 0.2628 | 0.4162 | 0.3209 | 0.5918 |
| Wetspot | 0.0742 | 0.1381 | 0.0942 | 0.2583 |
| ExposedRebars | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Metrics are pooled over the held-out subset, with a fixed probability threshold of 0.5.
Macro scores average the six target classes; overlapping labels are scored independently.
Training seconds include epoch validation and checkpoint writes. Total seconds also include
model setup, final evaluation and local artifact logging. Install/download time is excluded.

Failed runs are retained in mlflow-runs.json; only completed evaluated runs appear above.


## Actual runtimes and verification

Hardware: Intel Core Ultra X9 388H, Windows, 32 GB installed memory; PyTorch CPU 2.7.1,
Python 3.11. No GPU training was used.

- Selected image download/preparation: **114.76 seconds**.
  This started with the source annotation JSON cached from the licence/source inspection;
  it excludes that initial metadata download and dependency installation.
- Training plus epoch validation/checkpointing across all runs: **2953.77 seconds
  (49.23 minutes)**.
- Total measured run time across the three runs: **3042.81 seconds
  (50.71 minutes)**, including setup, final evaluation and artifact logging,
  excluding package installation and dataset preparation. These are execution times, not
  elapsed calendar time between chat messages.
- Selected checkpoint is epoch **6**. Its final validation+test evaluation
  took **17.99 seconds**.
- Real held-out CLI inference on `dacl10k_v2_validation_0001.jpg`: **0.623 seconds**
  from model setup through inference/output, or **14.641 seconds**
  including interpreter/import startup. It produced six boolean masks of verified shape
  `[6, 768, 1024]`. This is one measured invocation, not a throughput benchmark.
- Local pytest: **14 passed, 2 warnings in 19.58s**.
- Rebuilt Docker container, networking disabled: **14 passed, 2 warnings in 5.33s**.
- Ruff passed. The two test warnings are MLflow/Pydantic deprecations, not failed tests.
- Initial CI passed: https://github.com/kianshafiei/building-defect-diagnosis/actions/runs/49006278567
  Final-commit CI is linked from the repository's Actions badge.

An initial dependency installation selected an incompatible PyTorch version. It was repaired
to the pinned CPU build before preparation and training; `pip check` passed. All three actual
training runs finished normally and are retained, including the zero-score BCE experiment.

## Failure cases and limits

The selected model's local MLflow overlays include three zero-present-class-IoU examples:

- `dacl10k_v2_validation_0001`: missed all 111 annotated wetspot pixels at evaluation
  resolution and predicted several other defect regions where none of those classes were annotated.
- `dacl10k_v2_validation_0128`: missed all 54,479 annotated wetspot pixels and made
  false-positive predictions for multiple classes.
- `dacl10k_v2_validation_0377`: missed all 2,257 annotated crack pixels.

The selected rust example `dacl10k_v2_validation_0892` has present-class IoU 0.8713,
but also false positives in other channels. That single-image score excludes absent
classes and must not be confused with the six-class dataset mIoU.

Rust is the strongest selected-model class (IoU 0.2628); precision for
spalling, efflorescence and wetspot is low. Small data, short training, class imbalance,
coarse polygon labels and square downsampling are plausible contributors, not proven causal
findings. Only one seed was trained; no confidence intervals or independent bridge-site
validation were performed. Near duplicates or shared bridges cannot be ruled out because
bridge identifiers are unavailable in the mirror. The exposed-rebar test support is only
six images. Predictions must not be used for condition, severity or safety decisions.

## Paper comparison

Flotzinger, Rösch and Braml, WACV 2024, report **0.414 validation mIoU / 0.424 test mIoU**
for FPN + EfficientNet-B4 with auxiliary loss (Tables 3–4). Those are published values;
the baseline was not rerun here. Their original full 18-class benchmark uses 512 × 512
inputs and 30 epochs; this experiment uses six v2 classes, selected internal subsets,
384 × 384 inputs, a lighter model and eight epochs. This is contextual comparison only:
**no like-for-like ranking or claim to beat the paper is supported**.
See README for the paper links and the relevant published per-class values.

## Licence and data handling

Authors: Johannes Flotzinger, Philipp J. Rösch and Thomas Braml, WACV 2024.
The authors' CC BY-NC 4.0 terms are quoted and cited in README, taking precedence here over
the mirror's CC BY 4.0 card. **Non-commercial use only**, including trained weights.
No images, masks, polygon annotations or image overlays are committed or redistributed.
Data, local MLflow artifacts and weights are gitignored and excluded from Docker build context.
The comparison screenshot contains metrics only and is delivered locally, outside the repository.

## Commands

From the repository in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m defects.data
.\.venv\Scripts\python.exe -m defects.train --epochs 8 --threads 4 --max-seconds 3000
.\.venv\Scripts\python.exe -m defects.export
.\.venv\Scripts\python.exe -m defects.infer data/images/dacl10k_v2_validation_0001.jpg --checkpoint artifacts/625c9cb3053d4506ab9a181ee1f2268d/best.pt
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
docker compose run --build --rm tests
```

Do not rerun training merely to inspect results: use `defects.export` or the MLflow UI.
Machine-readable evidence is in `results/`; full artifacts remain in local `mlruns/` and
`artifacts/`. The checkpoint hash is recorded in `results/checkpoint-verification.json`.
Day 5 reporting and later tasks were not started.
