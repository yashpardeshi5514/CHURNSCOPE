import json
import joblib
import numpy as np
import pandas as pd
import pytest

from pathlib import Path


PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "churnscope_model.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "model_metadata.json"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_data.csv"
)


@pytest.fixture(scope="module")
def trained_model():

    return joblib.load(
        MODEL_PATH
    )


@pytest.fixture(scope="module")
def sample_features():

    df = pd.read_csv(
        DATA_PATH
    )

    return df.drop(
        columns=["customerID", "Churn"]
    ).head(10)


@pytest.fixture(scope="module")
def metadata():

    with open(
        METADATA_PATH,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def test_model_file_exists():

    assert MODEL_PATH.exists()


def test_metadata_file_exists():

    assert METADATA_PATH.exists()


def test_model_pipeline_steps(
    trained_model
):

    assert "preprocessor" in (
        trained_model.named_steps
    )

    assert "model" in (
        trained_model.named_steps
    )


def test_model_classes(
    trained_model
):

    assert set(
        trained_model.classes_
    ) == {0, 1}


def test_prediction_shape(
    trained_model,
    sample_features
):

    predictions = trained_model.predict(
        sample_features
    )

    assert len(predictions) == len(
        sample_features
    )


def test_valid_prediction_labels(
    trained_model,
    sample_features
):

    predictions = trained_model.predict(
        sample_features
    )

    assert np.isin(
        predictions,
        [0, 1]
    ).all()


def test_probability_shape(
    trained_model,
    sample_features
):

    probabilities = (
        trained_model.predict_proba(
            sample_features
        )
    )

    assert probabilities.shape == (
        len(sample_features),
        2
    )


def test_probability_range(
    trained_model,
    sample_features
):

    probabilities = (
        trained_model.predict_proba(
            sample_features
        )
    )

    assert np.isfinite(
        probabilities
    ).all()

    assert (
        probabilities >= 0
    ).all()

    assert (
        probabilities <= 1
    ).all()


def test_probability_sum(
    trained_model,
    sample_features
):

    probabilities = (
        trained_model.predict_proba(
            sample_features
        )
    )

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_reproducible_predictions(
    trained_model,
    sample_features
):

    first = trained_model.predict_proba(
        sample_features
    )

    second = trained_model.predict_proba(
        sample_features
    )

    assert np.allclose(
        first,
        second
    )


def test_metadata_consistency(
    trained_model,
    metadata
):

    classifier = trained_model.named_steps[
        "model"
    ]

    assert metadata["classifier_type"] == (
        type(classifier).__name__
    )

    assert metadata["positive_class"] == 1

    assert metadata[
        "use_engineered_features"
    ] == (
        "feature_engineering"
        in trained_model.named_steps
    )


def test_input_feature_schema(
    sample_features,
    metadata
):

    assert list(
        sample_features.columns
    ) == metadata[
        "original_input_features"
    ]