"""Light calibrated classifiers on frozen embeddings."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder


def train_head(X: np.ndarray, y: np.ndarray):
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)
    n_classes = len(encoder.classes_)
    base = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
    cv = 3 if len(X) >= n_classes * 3 else 2
    if len(X) < 8 or n_classes < 2:
        model = base.fit(X, y_enc)
    else:
        try:
            model = CalibratedClassifierCV(base, method="sigmoid", cv=min(cv, np.bincount(y_enc).min()))
            model.fit(X, y_enc)
        except Exception:
            model = base.fit(X, y_enc)
    return {"model": model, "encoder": encoder, "classes": list(encoder.classes_)}


def predict_proba(head: dict, X: np.ndarray) -> np.ndarray:
    return head["model"].predict_proba(X)


def train_noise(X_bio: np.ndarray, X_noise: np.ndarray):
    X = np.vstack([X_bio, X_noise])
    y = np.r_[np.zeros(len(X_bio)), np.ones(len(X_noise))]
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X, y)
    return clf
