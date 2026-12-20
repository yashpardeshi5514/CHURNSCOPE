"""
CHURNSCOPE - Machine Learning Pipeline

Provides reusable preprocessing and model
pipeline construction functions.
"""

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.feature_engineering import (
    CustomerFeatureEngineer
)


RANDOM_STATE = 42
TEST_SIZE = 0.20


ORIGINAL_NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


ORIGINAL_BINARY_FEATURES = [
    "SeniorCitizen"
]


ORIGINAL_CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]


ENGINEERED_NUMERICAL_FEATURES = [
    "TotalServices",
    "AverageMonthlySpend"
]


ENGINEERED_BINARY_FEATURES = [
    "HasSupport",
    "HasSecurity",
    "IsMonthlyContract",
    "IsAutoPayment",
    "HasInternet",
    "HasStreaming",
    "IsNewCustomer"
]


ENGINEERED_CATEGORICAL_FEATURES = [
    "TenureGroup"
]


def build_preprocessor(
    use_engineered_features=True
):
    """Create the column preprocessing pipeline."""

    numerical_features = (
        ORIGINAL_NUMERICAL_FEATURES.copy()
    )

    binary_features = (
        ORIGINAL_BINARY_FEATURES.copy()
    )

    categorical_features = (
        ORIGINAL_CATEGORICAL_FEATURES.copy()
    )

    if use_engineered_features:

        numerical_features += (
            ENGINEERED_NUMERICAL_FEATURES
        )

        binary_features += (
            ENGINEERED_BINARY_FEATURES
        )

        categorical_features += (
            ENGINEERED_CATEGORICAL_FEATURES
        )

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    binary_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "binary",
                binary_pipeline,
                binary_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ],
        remainder="drop",
        verbose_feature_names_out=True
    )


def build_pipeline(
    model,
    use_engineered_features=True
):
    """
    Create an end-to-end machine learning pipeline.

    Supports models with and without additional
    engineered features.
    """

    steps = []

    if use_engineered_features:

        steps.append(
            (
                "feature_engineering",
                CustomerFeatureEngineer()
            )
        )

    steps.append(
        (
            "preprocessor",
            build_preprocessor(
                use_engineered_features
            )
        )
    )

    steps.append(
        (
            "model",
            model
        )
    )

    return Pipeline(steps=steps)