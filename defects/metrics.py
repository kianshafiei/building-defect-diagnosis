"""Dataset-pooled multi-label metrics. Empty denominators score zero, explicitly."""

import numpy as np
import torch

from defects import CLASSES


def counts(prediction, target):
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("Expected matching N,C,H,W tensors")
    prediction, target = prediction.bool(), target.bool()
    axes = (0, 2, 3)
    return (
        torch.stack(
            (
                (prediction & target).sum(axes),
                (prediction & ~target).sum(axes),
                (~prediction & target).sum(axes),
            )
        )
        .cpu()
        .numpy()
    )


def summarize(total, prefix):
    tp, fp, fn = np.asarray(total, dtype=float)
    result = {}
    formulas = {
        "iou": (tp, tp + fp + fn),
        "dice": (2 * tp, 2 * tp + fp + fn),
        "precision": (tp, tp + fp),
        "recall": (tp, tp + fn),
    }
    for metric, (numerator, denominator) in formulas.items():
        values = np.divide(numerator, denominator, out=np.zeros_like(tp), where=denominator > 0)
        result[f"{prefix}_macro_{metric}"] = float(values.mean())
        result.update(
            {
                f"{prefix}_{label}_{metric}": float(v)
                for label, v in zip(CLASSES, values, strict=True)
            }
        )
    return result
