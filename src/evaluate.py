"""Evaluate the fitted SVM branch and its parent stack on a single held-out matrix."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.compare import compare, load, write_predictions


def export_comparison(classifier, features, labels, stack_predictions, destination: Path) -> dict:
    baseline = classifier.named_estimators_["svm"]
    # StackingClassifier trains its branches with integer-encoded class labels.
    encoded = np.asarray(baseline.predict(features))
    if encoded.ndim != 1 or encoded.dtype.kind not in "iu" or np.any(
        (encoded < 0) | (encoded >= len(classifier.classes_))
    ):
        raise ValueError("Invalid SVM class index")
    svm_predictions = classifier.classes_[encoded]
    labels = np.asarray(labels).reshape(-1)
    if labels.dtype.kind not in "iu":
        raise ValueError("The course dataset requires integer class labels")
    destination.mkdir(parents=True, exist_ok=True)
    first = destination / "svm-predictions.csv"
    second = destination / "stack-predictions.csv"
    write_predictions(first, labels, svm_predictions)
    write_predictions(second, labels, stack_predictions)
    result = compare(load(first), load(second))
    (destination / "paired-metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result
