"""Three predeclared CPU experiments. Checkpoint selection uses validation only."""

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from defects import CLASSES
from defects.data import DefectDataset, sha256
from defects.metrics import counts, summarize
from defects.model import build_model

EXPERIMENT = "dacl10k-six-class-cpu"
CONFIGS = [
    {"name": "bce", "loss": "bce", "lr": 0.001, "augment": False},
    {"name": "bce_dice", "loss": "bce_dice", "lr": 0.001, "augment": False},
    {"name": "weighted_bce_dice_flip", "loss": "weighted_bce_dice", "lr": 0.001, "augment": True},
]


def loss_value(logits, target, kind, positive_weight):
    weight = positive_weight[None, :, None, None] if kind.startswith("weighted") else None
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    if kind == "bce":
        return bce
    probability = logits.sigmoid()
    axes = (0, 2, 3)
    dice = (2 * (probability * target).sum(axes) + 1) / (
        probability.sum(axes) + target.sum(axes) + 1
    )
    return 0.5 * bce + 0.5 * (1 - dice.mean())


def evaluate(model, loader, prefix):
    model.eval()
    total = np.zeros((3, len(CLASSES)), dtype=np.int64)
    per_image = []
    with torch.inference_mode():
        for images, targets, names in loader:
            predictions = model(images).sigmoid() >= 0.5
            total += counts(predictions, targets)
            for p, y, name in zip(predictions, targets, names, strict=True):
                count = counts(p[None], y[None])
                present = (count[0] + count[2]) > 0
                iou = count[0] / np.maximum(count.sum(0), 1)
                per_image.append(
                    {
                        "name": name,
                        "present_class_iou": float(iou[present].mean()) if present.any() else None,
                        "counts": count.tolist(),
                    }
                )
    return summarize(total, prefix), total, per_image


def overlays(model, dataset, rows, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from defects.data import MEAN, STD

    eligible = [r for r in rows if r["present_class_iou"] is not None]
    ranked = sorted(eligible, key=lambda x: x["present_class_iou"])
    chosen = ranked[:3] + ranked[-1:]
    name_to_index = {r["name"]: i for i, r in enumerate(dataset.rows)}
    destination.mkdir(parents=True, exist_ok=True)
    for row in chosen:
        x, y, name = dataset[name_to_index[row["name"]]]
        with torch.inference_mode():
            prediction = (model(x[None]).sigmoid()[0] >= 0.5).numpy()
        image = ((x * STD + MEAN).permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        fig, axes = plt.subplots(len(CLASSES), 2, figsize=(8, 18))
        for index, label in enumerate(CLASSES):
            for col, (mask, title) in enumerate(
                [(y[index].numpy(), "annotation"), (prediction[index], "prediction")]
            ):
                axes[index, col].imshow(image)
                rgba = np.zeros((*mask.shape, 4))
                rgba[..., 0] = 1
                rgba[..., 3] = mask * 0.5
                axes[index, col].imshow(rgba)
                axes[index, col].set_title(f"{label}: {title}")
                axes[index, col].axis("off")
        fig.suptitle(f"{name}; present-class IoU {row['present_class_iou']:.3f}")
        fig.tight_layout()
        fig.savefig(destination / f"{name}.png", dpi=100)
        plt.close(fig)
    return chosen


def train_run(config, root, epochs=8, seed=42, threads=4, max_seconds=3000):
    started = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=config["name"]) as run:
        run_id = run.info.run_id
        mlflow.log_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
            "environment/pip-freeze.txt",
        )
        for source in ("train.py", "model.py", "data.py", "metrics.py", "infer.py"):
            mlflow.log_artifact(str(Path(__file__).parent / source), "source")
        out = Path("artifacts") / run_id
        out.mkdir(parents=True, exist_ok=True)
        mlflow.log_params(
            {
                **config,
                "encoder": "mobilenet_v2",
                "encoder_weights": "imagenet",
                "model": "Unet",
                "decoder_channels": "128,64,32,16,8",
                "seed": seed,
                "epochs_requested": epochs,
                "batch_size": 4,
                "threads": threads,
                "device": "cpu",
                "threshold": 0.5,
                "max_training_seconds": max_seconds,
                "manifest_sha256": sha256(Path(root) / "manifest.json"),
            }
        )
        mlflow.set_tags(
            {
                "data_license": "CC BY-NC 4.0",
                "weights_use": "non-commercial only",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "torch": torch.__version__,
                "selection": "best validation macro IoU; fixed threshold 0.5",
            }
        )
        dataset = DefectDataset(root, "train", config["augment"])
        val = DefectDataset(root, "val")
        test = DefectDataset(root, "test")
        size = dataset.manifest["image_size"]
        mlflow.log_params(
            {
                "image_size": size,
                "n_train": len(dataset),
                "n_val": len(val),
                "n_test": len(test),
                "dataset_revision": dataset.manifest["revision"],
            }
        )
        mlflow.log_artifact(str(Path(root) / "manifest.json"), "provenance")
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0, generator=generator)
        val_loader = DataLoader(val, batch_size=4, num_workers=0)
        test_loader = DataLoader(test, batch_size=4, num_workers=0)
        pixels = np.array([row["positive_pixels"] for row in dataset.rows]).sum(0)
        positive_weight = torch.tensor(
            np.clip((len(dataset) * size * size - pixels) / np.maximum(pixels, 1), 1, 20),
            dtype=torch.float32,
        )
        mlflow.log_dict(
            {label: float(w) for label, w in zip(CLASSES, positive_weight, strict=True)},
            "train_positive_weights.json",
        )
        model = build_model(pretrained=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0001)
        best = -1
        training_started = time.perf_counter()
        checkpoint = out / "best.pt"
        history = []
        for epoch in range(epochs):
            epoch_started = time.perf_counter()
            model.train()
            total_loss = 0.0
            for images, targets, _ in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_value(model(images), targets, config["loss"], positive_weight)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(images)
            metrics, _, _ = evaluate(model, val_loader, "val")
            metrics.update(
                {
                    "train_loss": total_loss / len(dataset),
                    "epoch_seconds": time.perf_counter() - epoch_started,
                }
            )
            mlflow.log_metrics(metrics, step=epoch + 1)
            history.append({"epoch": epoch + 1, **metrics})
            if metrics["val_macro_iou"] > best:
                best = metrics["val_macro_iou"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "classes": list(CLASSES),
                        "image_size": size,
                        "epoch": epoch + 1,
                        "config": config,
                        "license": "CC BY-NC 4.0; non-commercial use only",
                    },
                    checkpoint,
                )
            print(
                f"{config['name']} epoch {epoch + 1}/{epochs}: loss={metrics['train_loss']:.4f} "
                f"val_mIoU={metrics['val_macro_iou']:.4f} {metrics['epoch_seconds']:.1f}s",
                flush=True,
            )
            if time.perf_counter() - training_started >= max_seconds:
                mlflow.set_tag("time_limit_reached", "true")
                break
        training_seconds = time.perf_counter() - training_started
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"])
        evaluation_started = time.perf_counter()
        val_metrics, _, _ = evaluate(model, val_loader, "selected_val")
        test_metrics, test_counts, rows = evaluate(model, test_loader, "test")
        evaluation_seconds = time.perf_counter() - evaluation_started
        failure_cases = overlays(model, test, rows, out / "overlays")
        metrics = {
            **val_metrics,
            **test_metrics,
            "training_seconds": training_seconds,
            "evaluation_seconds": evaluation_seconds,
            "best_epoch": saved["epoch"],
            "epochs_completed": len(history),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_dict(
            {"counts": test_counts.tolist(), "class_order": list(CLASSES)},
            "test_confusion_counts.json",
        )
        mlflow.log_dict(rows, "test_per_image.json")
        mlflow.log_dict(history, "history.json")
        mlflow.log_dict(failure_cases, "failure_cases.json")
        mlflow.log_artifacts(str(out / "overlays"), "overlays_local_only")
        mlflow.log_artifact(str(checkpoint), "weights_noncommercial")
        metrics["total_seconds"] = time.perf_counter() - started
        mlflow.log_metric("total_seconds", metrics["total_seconds"])
        result = {
            "run_id": run_id,
            "config": config,
            "metrics": metrics,
            "checkpoint": str(checkpoint),
            "test_counts": test_counts.tolist(),
            "failure_cases": failure_cases,
        }
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            f"FINISHED {config['name']} {run_id}: test_mIoU={test_metrics['test_macro_iou']:.4f} "
            f"total={metrics['total_seconds']:.1f}s",
            flush=True,
        )
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-seconds", type=int, default=3000)
    parser.add_argument("--config", choices=[c["name"] for c in CONFIGS])
    args = parser.parse_args()
    selected = [c for c in CONFIGS if not args.config or c["name"] == args.config]
    for config in selected:
        train_run(
            config, args.root, args.epochs, threads=args.threads, max_seconds=args.max_seconds
        )


if __name__ == "__main__":
    main()
