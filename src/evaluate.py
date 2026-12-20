"""
CHURNSCOPE - Model Evaluation Utilities

Provides reusable classification, risk
segmentation and evaluation functions.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss
)


def validate_threshold(threshold):

    threshold = float(threshold)

    if not np.isfinite(threshold):

        raise ValueError(
            "Threshold must be finite."
        )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    return threshold


def validate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Probabilities must be finite."
        )

    if (
        (probabilities < 0).any()
        or
        (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    return probabilities


def classify_probabilities(
    probabilities,
    threshold=0.5
):

    threshold = validate_threshold(
        threshold
    )

    probabilities = validate_probabilities(
        probabilities
    )

    return (
        probabilities >= threshold
    ).astype(int)


def get_risk_level(probability):

    probability = float(probability)

    validate_probabilities([probability])

    if probability < 0.25:
        return "Low"

    if probability < 0.50:
        return "Moderate"

    if probability < 0.75:
        return "High"

    return "Critical"


def calculate_business_cost(
    false_positives,
    false_negatives,
    fp_cost=10,
    fn_cost=100
):

    values = [
        false_positives,
        false_negatives,
        fp_cost,
        fn_cost
    ]

    if not np.isfinite(values).all():

        raise ValueError(
            "Cost inputs must be finite."
        )

    if any(value < 0 for value in values):

        raise ValueError(
            "Cost inputs cannot be negative."
        )

    return (
        false_positives * fp_cost
        +
        false_negatives * fn_cost
    )


def evaluate_predictions(
    y_true,
    probabilities,
    threshold=0.5
):

    probabilities = validate_probabilities(
        probabilities
    )

    predictions = classify_probabilities(
        probabilities,
        threshold
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": float(threshold),

        "Accuracy": float(
            accuracy_score(
                y_true, predictions
            )
        ),

        "Precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "F1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y_true, probabilities
            )
        ),

        "Average_Precision": float(
            average_precision_score(
                y_true, probabilities
            )
        ),

        "Specificity": float(
            tn / (tn + fp)
            if tn + fp else 0
        ),

        "Brier_Score": float(
            brier_score_loss(
                y_true, probabilities
            )
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "Alert_Rate": float(
            predictions.mean()
        )
    }