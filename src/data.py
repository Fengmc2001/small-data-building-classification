from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _load_images(directory: Path) -> np.ndarray:
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG files found in {directory}")
    return np.asarray(
        [np.asarray(Image.open(path).convert("RGB"), dtype=np.float32).ravel() for path in paths]
    )


def load_dataset(root: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the course dataset without changing its directory layout.

    Expected layout:
        root/
          train/*.png, train-u/*.png, val/*.png
          y_train.npy, y_val.npy
    """
    root = Path(root)
    x_train = _load_images(root / "train")
    y_train = np.load(root / "y_train.npy")
    x_train_unlabeled = _load_images(root / "train-u")
    x_val = _load_images(root / "val")
    y_val = np.load(root / "y_val.npy")

    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("Image and label counts do not match.")
    return x_train, y_train, x_train_unlabeled, x_val, y_val
