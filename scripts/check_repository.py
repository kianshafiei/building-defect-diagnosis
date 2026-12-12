"""Fail if data, image-derived artifacts, checkpoints or credentials enter Git."""

import subprocess
from pathlib import PurePosixPath

tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
for path in filter(None, tracked):
    p = PurePosixPath(path)
    assert p.parts[0] not in {"data", "mlruns", "artifacts", ".venv", "work"}, path
    assert p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".npz", ".npy", ".pt", ".pth"}, path
    assert p.name != ".env", path
print("Repository contains no tracked dataset images, masks, local artifacts or checkpoints.")
