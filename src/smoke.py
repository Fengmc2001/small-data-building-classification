"""Fit the actual four-model stack on synthetic features, without loading images."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from src.evaluate import export_comparison
from src.model import add_pseudo_labels, build_classifier


def main():
    rng = np.random.default_rng(20261229)
    centers = rng.normal(0, 0.45, (4, 24))

    def sample(per_class):
        y = np.repeat(np.arange(4), per_class)
        return centers[y] + rng.normal(size=(len(y), 24)), y

    train, y = sample(128)
    unlabeled, _ = sample(10)
    valid, truth = sample(16)
    diagnostics = {}
    add_pseudo_labels(train, y, unlabeled, diagnostics=diagnostics)
    print("Original iteration limit", diagnostics, flush=True)
    x, y, kept = add_pseudo_labels(train, y, unlabeled, max_iter=200, diagnostics=diagnostics)
    print("Extended iteration limit", diagnostics, flush=True)
    assert diagnostics["converged"]
    assert len(train) + kept == len(x) == len(y)
    classifier = build_classifier().fit(x, y)
    predicted = classifier.predict(valid)
    with TemporaryDirectory() as tmp:
        report = export_comparison(classifier, valid, truth, predicted, Path(tmp))
        assert report["examples"] == len(valid) == sum(report["paired"].values())
        assert np.isclose(report["candidate_accuracy"], np.mean(predicted == truth))
        assert len(report["by_class"]) == 4
    print(f"Synthetic smoke test passed for {len(valid)} paired rows. No course images used.")


if __name__ == "__main__":
    main()
