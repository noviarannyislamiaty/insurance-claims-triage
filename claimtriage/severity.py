"""Severity classifier: TF-IDF(description) + scaled structured features -> logistic regression."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import STRUCT_COLUMNS, model_input
from .schema import ClaimExtraction, ClaimSubmission, Severity

CLASSES = [s.value for s in Severity]


def build_pipeline(seed: int = 0) -> Pipeline:
    pre = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text"),
        ("num", StandardScaler(), STRUCT_COLUMNS),
    ])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


class SeverityModel:
    def __init__(self, pipeline: Pipeline | None = None):
        self.pipeline = pipeline or build_pipeline()
        self.fitted = False

    def fit(self, subs: List[ClaimSubmission], exts: List[ClaimExtraction], y: List[str]) -> "SeverityModel":
        self.pipeline.fit(model_input(subs, exts), y)
        self.fitted = True
        return self

    def predict_with_confidence(self, subs: List[ClaimSubmission],
                                exts: List[ClaimExtraction]) -> List[Tuple[str, float]]:
        if not self.fitted:
            raise RuntimeError("SeverityModel is not fitted")
        proba = self.pipeline.predict_proba(model_input(subs, exts))
        classes = list(self.pipeline.classes_)
        idx = proba.argmax(axis=1)
        return [(classes[i], float(proba[r, i])) for r, i in enumerate(idx)]

    def predict(self, subs, exts) -> List[str]:
        return [p for p, _ in self.predict_with_confidence(subs, exts)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self.pipeline, fh)

    @classmethod
    def load(cls, path: Path) -> "SeverityModel":
        with open(path, "rb") as fh:
            m = cls(pickle.load(fh))
        m.fitted = True
        return m
