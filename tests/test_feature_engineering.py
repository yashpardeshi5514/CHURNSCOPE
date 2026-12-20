import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    load_data,
    clean_data
)

from src.feature_engineering import (
    engineer_features,
    CustomerFeatureEngineer,
    ENGINEERED_FEATURES
)

from src.pipeline import (
    build_preprocessor,
    build_pipeline
)


@pytest.fixture(scope="module")
def original_features():

    df = clean_data(load_data())

    return df.drop(
        columns=["customerID", "Churn"]
    )


@pytest.fixture(scope="module")
def engineered_data(original_features):

    return engineer_features(
        original_features
    )


def test_feature_count(
    original_features,
    engineered_data
):

    assert engineered_data.shape[1] == (
        original_features.shape[1] + 10
    )


def test_row_count_preserved(
    original_features,
    engineered_data
):

    assert len(original_features) == len(
        engineered_data
    )


def test_original_data_not_modified(
    original_features
):

    original_copy = original_features.copy(
        deep=True
    )

    engineer_features(original_features)

    pd.testing.assert_frame_equal(
        original_features,
        original_copy
    )


def test_all_engineered_features_present(
    engineered_data
):

    assert set(ENGINEERED_FEATURES).issubset(
        engineered_data.columns
    )


def test_no_missing_values(engineered_data):

    assert not engineered_data.isna().any().any()


def test_valid_service_count(engineered_data):

    assert engineered_data[
        "TotalServices"
    ].between(0, 9).all()


def test_finite_average_spending(
    engineered_data
):

    assert np.isfinite(
        engineered_data["AverageMonthlySpend"]
    ).all()


def test_zero_tenure_handling(
    original_features
):

    sample = original_features.iloc[
        [0]
    ].copy()

    sample["tenure"] = 0
    sample["TotalCharges"] = 0

    result = engineer_features(sample)

    assert result[
        "AverageMonthlySpend"
    ].iloc[0] == 0


def test_transformer_compatibility(
    original_features
):

    transformer = CustomerFeatureEngineer()

    result = transformer.fit_transform(
        original_features
    )

    assert result.shape[1] == 29


def test_preprocessor_output(
    engineered_data
):

    preprocessor = build_preprocessor(
        use_engineered_features=True
    )

    result = preprocessor.fit_transform(
        engineered_data
    )

    assert np.isfinite(result).all()


def test_pipeline_creation():

    pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000
        )
    )

    assert "feature_engineering" in (
        pipeline.named_steps
    )

    assert "preprocessor" in (
        pipeline.named_steps
    )

    assert "model" in pipeline.named_steps


def test_baseline_pipeline_creation():

    pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000
        ),
        use_engineered_features=False
    )

    assert "feature_engineering" not in (
        pipeline.named_steps
    )


def test_end_to_end_prediction():

    df = clean_data(load_data())

    X = df.drop(
        columns=["customerID", "Churn"]
    )

    y = df["Churn"]

    X_train, X_test, y_train, _ = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    )

    pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(
        X_test.head(5)
    )

    probabilities = pipeline.predict_proba(
        X_test.head(5)
    )

    assert len(predictions) == 5

    assert probabilities.shape == (5, 2)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )