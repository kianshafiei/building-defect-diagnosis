"""Export measured results from MLflow, never hand-enter metrics."""

import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from defects import CLASSES
from defects.train import EXPERIMENT


def main():
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise RuntimeError("No experiment exists; run training first")
    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])
    finished = [
        r for r in runs if r.info.status == "FINISHED" and "test_macro_iou" in r.data.metrics
    ]
    if not finished:
        raise RuntimeError("No completed, evaluated runs")
    output = Path("results")
    output.mkdir(exist_ok=True)
    exported = [
        {
            "run_id": r.info.run_id,
            "status": r.info.status,
            "start_time_ms": r.info.start_time,
            "end_time_ms": r.info.end_time,
            "params": r.data.params,
            "metrics": r.data.metrics,
        }
        for r in runs
    ]
    (output / "mlflow-runs.json").write_text(json.dumps(exported, indent=2), encoding="utf-8")
    table = [
        "| Configuration | Selected val mIoU | Test mIoU | Test Dice | Precision | Recall | Training s | Total s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in finished:
        m = run.data.metrics
        vals = [
            m[key]
            for key in (
                "selected_val_macro_iou",
                "test_macro_iou",
                "test_macro_dice",
                "test_macro_precision",
                "test_macro_recall",
            )
        ]
        table.append(
            f"| {run.data.params['name']} | "
            + " | ".join(f"{v:.4f}" for v in vals)
            + f" | {m['training_seconds']:.2f} | {m['total_seconds']:.2f} |"
        )
    selected = max(finished, key=lambda r: r.data.metrics["selected_val_macro_iou"])
    table += [
        "",
        f"Selected by validation only: `{selected.data.params['name']}` (`{selected.info.run_id}`).",
        "",
        "| Class | Test IoU | Dice | Precision | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in CLASSES:
        values = [
            selected.data.metrics[f"test_{label}_{metric}"]
            for metric in ("iou", "dice", "precision", "recall")
        ]
        table.append(f"| {label} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    table += [
        "",
        "Metrics are pooled over the held-out subset, with a fixed probability threshold of 0.5.",
        "Macro scores average the six target classes; overlapping labels are scored independently.",
        "Training seconds include epoch validation and checkpoint writes. Total seconds also include",
        "model setup, final evaluation and local artifact logging. Install/download time is excluded.",
        "",
        "Failed runs are retained in mlflow-runs.json; only completed evaluated runs appear above.",
    ]
    (output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    (output / "selected.json").write_text(
        json.dumps(
            {
                "run_id": selected.info.run_id,
                "checkpoint": f"artifacts/{selected.info.run_id}/best.pt",
            },
            indent=2,
        )
    )
    readme = Path("README.md")
    marker = "<!-- MLFLOW_RESULTS -->"
    base = readme.read_text(encoding="utf-8").split(marker)[0].rstrip()
    readme.write_text(base + "\n\n" + marker + "\n## Measured MLflow results\n\n"
                      + "\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
