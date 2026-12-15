# Building defect diagnosis — non-commercial research demo

[![CI](https://github.com/kianshafiei/building-defect-diagnosis/actions/workflows/ci.yml/badge.svg)](https://github.com/kianshafiei/building-defect-diagnosis/actions/workflows/ci.yml)

A CPU-sized experiment in segmenting six bridge-inspection defects: crack, spalling,
efflorescence, rust, wetspot and exposed rebar. U-Net uses an ImageNet-pretrained
MobileNetV2 encoder with a reduced-width decoder and six independent sigmoid outputs.
Overlapping defects remain overlapping: this is **multi-label**, not softmax segmentation.

**Non-commercial use only.** This is an educational portfolio/research demonstration,
not a validated building survey, structural diagnosis or safety assessment. Human review
is required. Bridge imagery does not establish performance on school buildings or interiors.

**Measured outcome:** selected-model test mIoU 0.0759, Dice 0.1296; crack and exposed-rebar
IoU are zero. The pipeline works, but the model is not reliable for surveying.
See [the completion report](REPORT.md) for timings, failure cases and verification.

## Data, permission and attribution

Dataset: **dacl10k v2**, by **Johannes Flotzinger, Philipp J. Rösch and Thomas Braml**.
Their WACV 2024 supplementary material, section A.2, grants use under
**Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.
The [authors' toolkit](https://github.com/phiyodr/dacl10k-toolkit#%EF%B8%8F-data)
also explicitly identifies this licence.

> Permission is granted to use the data, given that you agree to the Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license.

Sources: [paper](https://openaccess.thecvf.com/content/WACV2024/papers/Flotzinger_dacl10k_Benchmark_for_Semantic_Bridge_Damage_Segmentation_WACV_2024_paper.pdf),
[supplement, A.2](https://openaccess.thecvf.com/content/WACV2024/supplemental/Flotzinger_dacl10k_Benchmark_for_WACV_2024_supplemental.pdf),
[licence terms](https://creativecommons.org/licenses/by-nc/4.0/).
The [Voxel51 Hugging Face mirror](https://huggingface.co/datasets/Voxel51/dacl10k) card says
CC BY 4.0; **this project follows the stricter authors' CC BY-NC 4.0 terms**.

No dataset images, masks, annotation polygons or image-derived overlays are committed or
redistributed. Download scripts fetch selected records directly from the source mirror.
All data and MLflow image artifacts stay in gitignored directories. **Trained weights
are for non-commercial use only** and remain local. Attribution applies to the dataset;
the authors do not endorse this project. Derived local data are resized/rasterized as described below.

```bibtex
@inproceedings{flotzinger2024dacl10k,
  title={dacl10k: Benchmark for Semantic Bridge Damage Segmentation},
  author={Flotzinger, Johannes and Rösch, Philipp J. and Braml, Thomas},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  year={2024},
  pages={8629--8638}
}
```

## Dataset card and split protocol

- Source mirror revision: `7aa4a3e6fd8818d94bdf51b9d02ea0443808f68b`.
- Source annotations are normalized polygons, not bounding boxes. Independent binary
  masks are rasterized at 384 × 384; images are bilinearly resized to the same square.
  This distorts aspect ratios and can lose thin cracks. Metrics use this resized grid,
  not native-resolution evaluation. Annotations are coarse; unlabelled is not proof of absence.
- Seed 42. Internal validation is selected first from the official training pool;
  training uses disjoint remaining official training images. The internal held-out test
  comes only from the public official validation pool. The official hidden test is unused.
- Requested subset sizes: 360 train, 72 validation, 72 held-out test. Class-coverage
  sampling first includes `count // 12` candidates per target class, then random fill.
  This intentionally changes prevalence and is not a representative benchmark sample.
- Images with no selected target can be included as negatives. Other labels are outside
  this model's scope, not collapsed into one of the six defects.
- Names and exact SHA-256 image hashes are checked for cross-split overlap. Bridge IDs
  are unavailable in the mirror, so scene/bridge-level independence and near-duplicate
  absence cannot be guaranteed. The local manifest records IDs, hashes and class counts.

## Reproduce

Python 3.11; CPU only. In PowerShell, replace `python` with `.venv\Scripts\python.exe`
after creating the environment (on Linux/macOS use `.venv/bin/python`).

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python -m defects.data
python -m defects.train --epochs 8 --threads 4 --max-seconds 3000
python -m defects.export
python -m pytest -q
python -m ruff check .
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

The first training run downloads ImageNet weights. Three configurations share the same
split and initialization seed: BCE, BCE+Dice, and weighted BCE+Dice with horizontal flips.
The final variant changes both weighting and augmentation; it does not isolate their effects.
All encoder and decoder parameters are fine-tuned. Positive weights use training pixels
only, clipped to [1,20]. Threshold is fixed at 0.5. Each run keeps the epoch with highest
validation macro IoU. No threshold or checkpoint tuning uses the held-out test.
The 3,000-second cap is checked after each epoch; one epoch can overrun it.

MLflow file tracking starts before model creation, records all three configurations,
epoch/per-class metrics, checkpoint selection, durations, provenance, test confusion
counts, failure cases, local overlays and non-commercial checkpoints. Failed runs are
retained. Synthetic fixtures are used only for software tests, never reported as model results.

Inference uses a checkpoint path from `results/selected.json`:

```sh
python -m defects.infer path/to/photo.jpg --checkpoint artifacts/RUN_ID/best.pt
```

Outputs in `artifacts/inference`: six binary masks at the original image dimensions and
JSON findings containing defect type, area percentage and confidence. Confidence is
mean predicted probability on positive pixels, **uncalibrated**; absent predictions use
null confidence. Area is percentage of image pixels, not physical area, and overlapping
class percentages can sum above 100%. Any positive pixel triggers `present`; isolated
false positives therefore require human review.

## Docker and CI

```sh
docker compose run --build --rm tests
docker compose run --build --rm train python -m defects.data
docker compose run --rm train
```

Docker uses Python 3.11 slim, a non-root user (UID 10001), pinned direct dependencies,
and a restricted build context that excludes data and weights. The test container has
no network. CI runs Ruff, pytest and a tracked-file audit; it does not download the
dataset, fetch pretrained weights, train a model or require secrets. On Linux, writable
bind-mounted directories must be accessible to UID 10001.

## Results and comparison limits

Measured results are generated from MLflow into [results/comparison.md](results/comparison.md).
The paper's best FPN + EfficientNet-B4 with auxiliary loss reports validation mIoU
**0.414** and test mIoU **0.424** (Tables 3–4). These are **published numbers, not runs
reproduced here**. The paper evaluates the full original 18-class benchmark; this demo
uses six classes from v2, a much smaller selected subset, different internal splits,
384-pixel square resizing (the paper uses 512 × 512), a lighter model and eight CPU epochs
(the paper trains for 30 epochs). The scores are not
directly comparable and cannot support a claim to beat the baseline.


For reference only, Table 4 reports these **published test IoUs** for the overlapping
class names. These are not matched-split comparisons with this demo:

| Class | Paper test IoU |
|---|---:|
| Crack | 0.286 |
| Spalling | 0.406 |
| Efflorescence | 0.415 |
| Rust | 0.450 |
| Wetspot | 0.243 |
| ExposedRebars | 0.358 |

<!-- MLFLOW_RESULTS -->
## Measured MLflow results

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
