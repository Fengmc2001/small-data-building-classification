from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.decomposition import KernelPCA
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC
from xgboost import XGBClassifier


def add_pseudo_labels(
    x_labeled: np.ndarray,
    y_labeled: np.ndarray,
    x_unlabeled: np.ndarray,
    confidence_threshold: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Use graph-based label propagation and keep only confident pseudo-labels."""
    x_combined = np.concatenate([x_labeled, x_unlabeled])
    y_combined = np.concatenate([y_labeled, np.full(len(x_unlabeled), -1)])
    ssl = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.8, max_iter=30, n_jobs=-1)
    ssl.fit(x_combined, y_combined)

    probabilities = ssl.predict_proba(x_unlabeled)
    keep = probabilities.max(axis=1) >= confidence_threshold
    pseudo_labels = ssl.transduction_[-len(x_unlabeled) :][keep]
    return np.concatenate([x_labeled, x_unlabeled[keep]]), np.concatenate([y_labeled, pseudo_labels]), int(keep.sum())


def build_classifier() -> StackingClassifier:
    """Build the retained hybrid classifier from the final course experiments."""
    svm = Pipeline(
        [
            ("power", PowerTransformer()),
            ("kpca", KernelPCA(n_components=300, kernel="cosine")),
            ("svm", SVC(C=3, kernel="rbf", gamma="scale", probability=True, class_weight="balanced")),
        ]
    )
    estimators = [
        ("rf", RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42, n_jobs=1)),
        ("lgbm", LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=1, verbose=-1)),
        (
            "xgb",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=1,
            ),
        ),
        ("svm", svm),
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"),
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=1,
        passthrough=True,
    )
