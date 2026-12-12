"""Image -> independent masks, image-area percentages and uncalibrated confidence."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from defects import CLASSES
from defects.data import MEAN, STD
from defects.model import build_model


def predict(image, model, size=384, threshold=0.5):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must lie between zero and one")
    image = image.convert("RGB")
    width, height = image.size
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float() / 255
    model.eval()
    with torch.inference_mode():
        logits = model(((tensor - MEAN) / STD)[None])
        probability = torch.nn.functional.interpolate(
            logits.sigmoid(), size=(height, width), mode="bilinear", align_corners=False
        )[0].numpy()
    masks = probability >= threshold
    findings = []
    for index, label in enumerate(CLASSES):
        mask = masks[index]
        findings.append(
            {
                "defect_type": label,
                "present": bool(mask.any()),
                "area_percent": float(mask.mean() * 100),
                "confidence": float(probability[index][mask].mean()) if mask.any() else None,
            }
        )
    return masks, findings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="artifacts/inference")
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != list(CLASSES):
        raise ValueError("Checkpoint class order mismatch")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    with Image.open(args.image) as image:
        masks, findings = predict(image, model, checkpoint["image_size"])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "masks.npz", masks=masks)
    result = {
        "findings": findings,
        "elapsed_seconds": time.perf_counter() - started,
        "notice": "Non-commercial research demo. Confidence is uncalibrated; human review required. "
        "Area is image-pixel fraction, not physical damage area; classes can overlap.",
    }
    (out / "findings.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
