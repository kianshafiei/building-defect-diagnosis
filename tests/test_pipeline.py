import json

import numpy as np
import pytest
import torch
from PIL import Image

from defects import CLASSES
from defects.data import DefectDataset, choose, rasterize, split_samples
from defects.infer import predict
from defects.metrics import counts, summarize
from defects.model import build_model
from defects.train import loss_value


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


def sample(name, split="train", labels=CLASSES):
    return {
        "name": name,
        "tags": [split],
        "semseg_ground_truth_filled": {
            "polylines": [
                {
                    "label": label,
                    "points": [[[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]],
                }
                for label in labels
            ]
        },
    }


def test_overlap_is_preserved():
    mask = rasterize(sample("one", labels=("Rust", "ExposedRebars")), 32)
    assert mask.shape == (6, 32, 32)
    assert mask[3, 16, 16] == mask[5, 16, 16] == 1
    assert mask[0].sum() == 0
    assert set(np.unique(mask)) == {0, 1}


def test_other_labels_not_relabelled_as_target():
    assert rasterize(sample("other", labels=("Bearing",)), 32).sum() == 0


def test_seeded_splits_are_disjoint_and_respect_source():
    samples = [sample(str(i)) for i in range(40)] + [
        sample("v" + str(i), "validation") for i in range(20)
    ]
    a = split_samples(samples, train_count=18, val_count=6, test_count=6)
    b = split_samples(list(reversed(samples)), train_count=18, val_count=6, test_count=6)
    assert a == b
    names = [{s["name"] for s in a[key]} for key in ("train", "val", "test")]
    assert not names[0] & names[1] and not names[0] & names[2] and not names[1] & names[2]
    assert all(s["tags"] == ["validation"] for s in a["test"])
    assert a != split_samples(samples, seed=43, train_count=18, val_count=6, test_count=6)


def test_missing_class_rejected():
    with pytest.raises(ValueError, match="Insufficient"):
        choose([sample("one", labels=("Crack",))], 1, 42)


def test_loader_normalization_and_binary_masks(tmp_path):
    (tmp_path / "prepared").mkdir()
    np.savez_compressed(
        tmp_path / "prepared/a.npz",
        image=np.full((32, 32, 3), 255, np.uint8),
        mask=rasterize(sample("a"), 32),
    )
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": {"train": [{"name": "a"}]}}))
    data = DefectDataset(tmp_path, "train")
    x, y, name = data[0]
    assert name == "a" and len(data) == 1
    assert x.shape == (3, 32, 32) and y.shape == (6, 32, 32)
    assert x[0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229)
    assert torch.all((y == 0) | (y == 1))


def test_metrics_known_confusion_and_pooled_counts():
    p = torch.tensor([1, 1, 0, 0]).reshape(1, 1, 2, 2).repeat(1, 6, 1, 1)
    y = torch.tensor([1, 0, 1, 0]).reshape(1, 1, 2, 2).repeat(1, 6, 1, 1)
    c = counts(p, y)
    assert np.array_equal(c, np.ones((3, 6)))
    metrics = summarize(c, "test")
    assert metrics["test_Crack_iou"] == pytest.approx(1 / 3)
    assert metrics["test_macro_dice"] == pytest.approx(0.5)
    assert metrics["test_Rust_precision"] == pytest.approx(0.5)
    assert metrics["test_Wetspot_recall"] == pytest.approx(0.5)
    assert np.array_equal(counts(torch.cat([p, p]), torch.cat([y, y])), c + c)


def test_empty_metrics_are_finite_zero():
    assert set(summarize(np.zeros((3, 6)), "test").values()) == {0.0}


def test_metrics_shape_validation():
    with pytest.raises(ValueError):
        counts(torch.zeros(6, 10, 10), torch.zeros(6, 10, 10))


class FixedModel(torch.nn.Module):
    def forward(self, x):
        result = torch.full((x.shape[0], 6, *x.shape[2:]), -10.0)
        result[:, 0] = 10
        return result


def test_inference_original_shape_area_and_confidence():
    masks, findings = predict(Image.new("RGB", (91, 53)), FixedModel(), size=64)
    assert masks.shape == (6, 53, 91)
    assert findings[0]["area_percent"] == 100
    assert findings[0]["confidence"] > 0.99
    assert findings[1]["area_percent"] == 0 and findings[1]["confidence"] is None


def test_inference_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        predict(Image.new("RGB", (10, 10)), FixedModel(), threshold=1)


def test_unet_real_architecture_shape_without_download():
    model = build_model(pretrained=False).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 64, 64))
    assert output.shape == (1, 6, 64, 64)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("kind", ["bce", "bce_dice", "weighted_bce_dice"])
def test_loss_gradients_are_finite(kind):
    logits = torch.zeros(2, 6, 32, 32, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 0, 8:24, 8:24] = 1
    loss = loss_value(logits, target, kind, torch.ones(6) * 3)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0
