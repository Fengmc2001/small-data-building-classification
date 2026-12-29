from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import timm
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

from src.data import load_dataset
from src.evaluate import export_comparison
from src.features import extract_features, make_loader
from src.model import add_pseudo_labels, build_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the small-data building classifier.")
    parser.add_argument("--data-root", required=True, help="Directory containing train/, train-u/, val/, and labels.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for local caches and trained artifacts.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--force-features", action="store_true", help="Recompute ConvNeXt features instead of using a local cache.")
    parser.add_argument("--compare-svm", action="store_true",
                        help="Compare the stack against its fitted SVM branch on the same examples.")
    parser.add_argument("--label-max-iter", type=int, default=30,
                        help="Label Spreading iteration limit. The original recipe used 30.")
    return parser.parse_args()


def get_features(args: argparse.Namespace, output_dir: Path):
    cache_file = output_dir / "features.npz"
    if cache_file.exists() and not args.force_features:
        with np.load(cache_file, allow_pickle=False) as data:
            return tuple(data[key] for key in ("x_train", "y_train", "x_unlabeled", "x_val", "y_val"))

    x_train, y_train, x_unlabeled, x_val, y_val = load_dataset(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("convnext_large_in22ft1k", pretrained=True, num_classes=0).to(device)
    x_train_features, _ = extract_features(make_loader(x_train, y_train, args.batch_size), model, device)
    x_unlabeled_features, _ = extract_features(make_loader(x_unlabeled, None, args.batch_size), model, device)
    x_val_features, _ = extract_features(make_loader(x_val, y_val, args.batch_size), model, device)
    np.savez_compressed(
        cache_file,
        x_train=x_train_features,
        y_train=y_train,
        x_unlabeled=x_unlabeled_features,
        x_val=x_val_features,
        y_val=y_val,
    )
    return x_train_features, y_train, x_unlabeled_features, x_val_features, y_val


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_unlabeled, x_val, y_val = get_features(args, output_dir)
    diagnostics = {}
    x_augmented, y_augmented, pseudo_label_count = add_pseudo_labels(
        x_train, y_train, x_unlabeled, max_iter=args.label_max_iter, diagnostics=diagnostics
    )

    classifier = build_classifier()
    classifier.fit(x_augmented, y_augmented)
    predictions = classifier.predict(x_val)
    accuracy = accuracy_score(y_val, predictions)

    joblib.dump(classifier, output_dir / "classifier.joblib")
    np.savetxt(output_dir / "confusion_matrix.csv", confusion_matrix(y_val, predictions), fmt="%d", delimiter=",")
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "validation_accuracy": accuracy,
                "label_spreading": diagnostics,
                "pseudo_labels_kept": pseudo_label_count,
                "training_examples_after_pseudo_labeling": len(y_augmented),
            },
            indent=2,
        )
        + "\n"
    )
    if args.compare_svm:
        paired = export_comparison(classifier, x_val, y_val, predictions, output_dir)
        print(f"Stack minus SVM: {paired['delta_percentage_points']:+.2f} percentage points")
    print(f"Validation accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
