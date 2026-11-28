import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from churn_ml.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, get_X_y, load_data
from churn_ml.pipeline import build_pipeline
from sklearn.linear_model import LogisticRegression

DATA_PATH = Path(__file__).parent.parent / "data" / "raw" / "telco_churn.csv"


@pytest.fixture(scope="module")
def df():
    return load_data(DATA_PATH)


def test_data_loads_expected_shape(df):
    assert len(df) == 7043
    assert "Churn" in df.columns


def test_total_charges_is_fully_numeric_after_cleaning(df):
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == 0


def test_new_customers_get_zero_total_charges(df):
    new_customers = df[df["tenure"] == 0]
    assert len(new_customers) > 0
    assert (new_customers["TotalCharges"] == 0.0).all()


def test_get_X_y_shapes_match(df):
    X, y = get_X_y(df)
    assert len(X) == len(y) == len(df)
    assert set(X.columns) == set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def test_target_is_binary(df):
    _, y = get_X_y(df)
    assert set(y.unique()) == {0, 1}


def test_target_column_not_leaked_into_features(df):
    X, _ = get_X_y(df)
    assert "Churn" not in X.columns


def test_churn_rate_is_plausible(df):
    _, y = get_X_y(df)
    rate = y.mean()
    assert 0.15 < rate < 0.40  # sanity check against the known ~26.5% real rate


def test_pipeline_fits_and_predicts_on_real_data(df):
    X, y = get_X_y(df)
    pipeline = build_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(X.iloc[:500], y.iloc[:500])
    preds = pipeline.predict(X.iloc[500:600])
    assert len(preds) == 100
    assert set(preds).issubset({0, 1})


def test_missing_data_file_raises():
    with pytest.raises(FileNotFoundError):
        load_data("data/raw/does_not_exist.csv")
