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
