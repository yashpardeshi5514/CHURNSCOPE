"""
CHURNSCOPE - Model Training

Reproducible model comparison, hyperparameter
optimization and pipeline serialization.

Run:
    python -m src.train
"""

import json
import joblib
import pandas as pd
import sklearn

from pathlib import Path

from sklearn.base import clone

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    RandomizedSearchCV
)

from sklearn.dummy import DummyClassifier

from sklearn.linear_model import (
    LogisticRegression
)

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from src.pipeline import build_pipeline


PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_data.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = (
    PROJECT_ROOT
    / "reports"
    / "training"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_JOBS = 2

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}


def get_models():

    return {
        "Dummy Classifier": DummyClassifier(
            strategy="prior"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE
        )
    }


def get_parameter_spaces():

    return {
        "Logistic Regression": {
            "model__C": [
                0.001, 0.01, 0.1,
                1, 10, 100
            ],

            "model__class_weight": [
                None, "balanced"
            ],

            "model__solver": [
                "lbfgs", "liblinear"
            ]
        },

        "Random Forest": {
            "model__n_estimators": [
                100, 150, 200, 300
            ],

            "model__max_depth": [
                5, 8, 12, 16, None
            ],

            "model__min_samples_split": [
                2, 5, 10, 20
            ],

            "model__min_samples_leaf": [
                1, 2, 4, 8
            ],

            "model__max_features": [
                "sqrt", "log2", 0.5
            ],

            "model__class_weight": [
                None, "balanced"
            ]
        },

        "Gradient Boosting": {
            "model__n_estimators": [
                50, 100, 150, 200
            ],

            "model__learning_rate": [
                0.01, 0.03, 0.05, 0.1
            ],

            "model__max_depth": [
                2, 3, 4, 5
            ],

            "model__min_samples_leaf": [
                2, 5, 10
            ],

            "model__subsample": [
                0.7, 0.85, 1.0
            ]
        }
    }


def load_training_data():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(
        columns=["customerID", "Churn"]
    )

    y = df["Churn"]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


def compare_models(
    X_train,
    y_train,
    models,
    cv
):

    results = []

    for name, model in models.items():

        feature_options = (
            [False]
            if name == "Dummy Classifier"
            else [False, True]
        )

        for use_features in feature_options:

            pipeline = build_pipeline(
                clone(model),
                use_engineered_features=(
                    use_features
                )
            )

            scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=SCORING,
                n_jobs=N_JOBS,
                return_train_score=True,
                error_score="raise"
            )

            result = {
                "Model": name,

                "Feature_Set": (
                    "Engineered"
                    if use_features
                    else "Original"
                ),

                "Accuracy":
                    scores["test_accuracy"].mean(),

                "Precision":
                    scores["test_precision"].mean(),

                "Recall":
                    scores["test_recall"].mean(),

                "F1":
                    scores["test_f1"].mean(),

                "ROC_AUC":
                    scores["test_roc_auc"].mean(),

                "ROC_AUC_STD":
                    scores["test_roc_auc"].std(),

                "Average_Precision":
                    scores[
                        "test_average_precision"
                    ].mean(),

                "Train_ROC_AUC":
                    scores["train_roc_auc"].mean()
            }

            result["Overfitting_Gap"] = (
                result["Train_ROC_AUC"]
                - result["ROC_AUC"]
            )

            results.append(result)

            print(
                f"{name} | "
                f"{result['Feature_Set']} | "
                f"ROC-AUC: "
                f"{result['ROC_AUC']:.4f}"
            )

    return pd.DataFrame(
        results
    ).sort_values(
        "ROC_AUC",
        ascending=False
    ).reset_index(drop=True)


def optimize_model(
    model,
    model_name,
    use_features,
    X_train,
    y_train,
    cv
):

    pipeline = build_pipeline(
        clone(model),
        use_engineered_features=use_features
    )

    search = RandomizedSearchCV(
        estimator=pipeline,

        param_distributions=(
            get_parameter_spaces()[model_name]
        ),

        n_iter=12,

        scoring=SCORING,

        refit="roc_auc",

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=N_JOBS,

        verbose=1,

        return_train_score=True,

        error_score="raise"
    )

    search.fit(
        X_train,
        y_train
    )

    return search


def main():

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train, X_test, y_train, _ = (
        load_training_data()
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = get_models()

    print("\nCHURNSCOPE - Model Training")

    print("=" * 60)

    results = compare_models(
        X_train,
        y_train,
        models,
        cv
    )

    best_initial = results[
        results["Model"] != "Dummy Classifier"
    ].iloc[0]

    model_name = best_initial["Model"]

    feature_set = best_initial["Feature_Set"]

    use_features = (
        feature_set == "Engineered"
    )

    print("\nSelected initial model:", model_name)

    search = optimize_model(
        models[model_name],
        model_name,
        use_features,
        X_train,
        y_train,
        cv
    )

    metric_mapping = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "ROC_AUC": "roc_auc",
        "Average_Precision": "average_precision"
    }

    if search.best_score_ > best_initial["ROC_AUC"]:

        final_pipeline = search.best_estimator_

        configuration = "Optimized"

        final_metrics = {
            name: float(
                search.cv_results_[
                    f"mean_test_{key}"
                ][search.best_index_]
            )

            for name, key in (
                metric_mapping.items()
            )
        }

    else:

        final_pipeline = build_pipeline(
            clone(models[model_name]),

            use_engineered_features=use_features
        )

        final_pipeline.fit(
            X_train,
            y_train
        )

        configuration = "Initial"

        final_metrics = {
            metric: float(
                best_initial[metric]
            )

            for metric in metric_mapping
        }

    model_path = (
        MODELS_DIR
        / "churnscope_model.joblib"
    )

    joblib.dump(
        final_pipeline,
        model_path,
        compress=3
    )

    classifier = final_pipeline.named_steps[
        "model"
    ]

    metadata = {
        "project": "CHURNSCOPE",

        "model_name": model_name,

        "classifier_type": (
            type(classifier).__name__
        ),

        "feature_set": feature_set,

        "configuration": configuration,

        "use_engineered_features": bool(
            use_features
        ),

        "training_samples": len(X_train),

        "testing_samples": len(X_test),

        "original_input_features": list(
            X_train.columns
        ),

        "positive_class": 1,

        "random_state": RANDOM_STATE,

        "test_size": TEST_SIZE,

        "cross_validation_folds": 5,

        "selection_metric": "ROC-AUC",

        "cross_validation_metrics": (
            final_metrics
        ),

        "model_parameters": (
            classifier.get_params()
        ),

        "best_search_parameters": (
            search.best_params_
        ),

        "model_size_mb": (
            model_path.stat().st_size
            / (1024 * 1024)
        ),

        "sklearn_version": (
            sklearn.__version__
        ),

        "test_evaluation_completed": False
    }

    with open(
        MODELS_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str
        )

    results.to_csv(
        REPORTS_DIR
        / "script_model_comparison.csv",

        index=False
    )

    pd.DataFrame(
        search.cv_results_
    ).to_csv(
        REPORTS_DIR
        / "script_hyperparameter_search.csv",

        index=False
    )

    print("\nTraining completed successfully!")

    print("Selected model:", model_name)

    print("Feature set:", feature_set)

    print("Configuration:", configuration)

    print(
        "Cross-validation ROC-AUC:",
        final_metrics["ROC_AUC"]
    )

    print("Model saved:", model_path)


if __name__ == "__main__":

    main()