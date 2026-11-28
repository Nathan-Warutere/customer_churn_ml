"""Preprocessing + model pipeline construction (mastery tier)."""
from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Numeric features get standard-scaled; categoricals get one-hot encoded.
    Built once and reused so train/test/production all apply identical
    transforms (fit only on training data to avoid leakage).
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(model: BaseEstimator) -> Pipeline:
    """Wrap a classifier in the shared preprocessing pipeline."""
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", model)])
