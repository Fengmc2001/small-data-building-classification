from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm


class TenCropDataset(Dataset):
    """Reconstruct flattened RGB images and apply deterministic TenCrop inference."""

    def __init__(self, x_flat: np.ndarray, y: np.ndarray | None = None) -> None:
        self.x_flat = x_flat
        self.y = y
        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.TenCrop(224),
                transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
                transforms.Lambda(
                    lambda crops: torch.stack(
                        [
                            transforms.Normalize(
                                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                            )(crop)
                            for crop in crops
                        ]
                    )
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.x_flat)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.x_flat[index].reshape(224, 224, 3).astype(np.uint8))
        label = -1 if self.y is None else self.y[index]
        return self.transform(image), label


def make_loader(x: np.ndarray, y: np.ndarray | None, batch_size: int = 8) -> DataLoader:
    return DataLoader(TenCropDataset(x, y), batch_size=batch_size, shuffle=False)


def extract_features(loader: DataLoader, model: torch.nn.Module, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Average ConvNeXt features across the ten deterministic crops."""
    model.eval()
    feature_batches, label_batches = [], []
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Extracting features"):
            batch_size, crops, channels, height, width = inputs.shape
            inputs = inputs.reshape(-1, channels, height, width).to(device)
            outputs = model(inputs).reshape(batch_size, crops, -1).mean(dim=1)
            feature_batches.append(outputs.cpu().numpy())
            label_batches.append(labels.numpy())
    return np.concatenate(feature_batches), np.concatenate(label_batches)
