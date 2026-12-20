import numpy as np
import pytest

from src.evaluate import (
    classify_probabilities,
    get_risk_level,
    calculate_business_cost,
    evaluate_predictions
)


def test_default_threshold():

    result = classify_probabilities(
        [0.1, 0.4, 0.5, 0.9]
    )

    assert np.array_equal(
        result,
        [0, 0, 1, 1]
    )


def test_custom_threshold():

    result = classify_probabilities(
        [0.1, 0.3, 0.6],
        threshold=0.3
    )

    assert np.array_equal(
        result,
        [0, 1, 1]
    )


def test_invalid_threshold():

    with pytest.raises(ValueError):

        classify_probabilities(
            [0.5],
            threshold=1.5
        )


def test_invalid_probability():

    with pytest.raises(ValueError):

        classify_probabilities(
            [1.2]
        )


def test_nan_probability():

    with pytest.raises(ValueError):

        classify_probabilities(
            [np.nan]
        )


def test_low_risk():

    assert get_risk_level(0.10) == "Low"


def test_moderate_risk():

    assert get_risk_level(0.25) == "Moderate"


def test_high_risk():

    assert get_risk_level(0.50) == "High"


def test_critical_risk():

    assert get_risk_level(0.75) == "Critical"

    assert get_risk_level(1.0) == "Critical"


def test_business_cost():

    result = calculate_business_cost(
        false_positives=10,
        false_negatives=5
    )

    assert result == 600


def test_negative_business_cost():

    with pytest.raises(ValueError):

        calculate_business_cost(
            false_positives=-1,
            false_negatives=5
        )


def test_evaluation_metrics():

    actual = [0, 0, 1, 1]

    probabilities = [
        0.1, 0.3, 0.8, 0.9
    ]

    metrics = evaluate_predictions(
        actual,
        probabilities
    )

    assert metrics["Accuracy"] == 1.0

    assert metrics["Recall"] == 1.0

    assert metrics["Precision"] == 1.0

    assert metrics["ROC_AUC"] == 1.0


def test_confusion_matrix_counts():

    metrics = evaluate_predictions(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.3, 0.9]
    )

    assert metrics["TN"] == 1
    assert metrics["FP"] == 1
    assert metrics["FN"] == 1
    assert metrics["TP"] == 1