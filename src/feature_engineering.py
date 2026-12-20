"""
CHURNSCOPE - Feature Engineering Module

Generates business-oriented customer features
for machine learning pipelines.
"""

import numpy as np
import pandas as pd

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)


SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


ENGINEERED_FEATURES = [
    "TenureGroup",
    "TotalServices",
    "HasSupport",
    "HasSecurity",
    "IsMonthlyContract",
    "IsAutoPayment",
    "AverageMonthlySpend",
    "HasInternet",
    "HasStreaming",
    "IsNewCustomer"
]


def engineer_features(df):
    """
    Generate customer behavior features.

    Parameters
    ----------
    df : pandas.DataFrame
        Original customer input features.

    Returns
    -------
    pandas.DataFrame
        Original and engineered features.
    """

    df = df.copy()

    # Customer lifecycle stage
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, np.inf],
        labels=[
            "0-6 Months",
            "7-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49+ Months"
        ]
    ).astype("string")

    # Total service components
    df["TotalServices"] = (
        df[SERVICE_COLUMNS]
        .eq("Yes")
        .sum(axis=1)
        +
        df["InternetService"]
        .ne("No")
        .astype(int)
    )

    # Technical support
    df["HasSupport"] = (
        df["TechSupport"] == "Yes"
    ).astype(int)

    # Online security
    df["HasSecurity"] = (
        df["OnlineSecurity"] == "Yes"
    ).astype(int)

    # Monthly contract
    df["IsMonthlyContract"] = (
        df["Contract"] == "Month-to-month"
    ).astype(int)

    # Automatic payment
    df["IsAutoPayment"] = (
        df["PaymentMethod"]
        .str.contains(
            "automatic",
            case=False,
            regex=False
        )
    ).astype(int)

    # Historical average monthly spending
    safe_tenure = df["tenure"].replace(
        0,
        np.nan
    )

    df["AverageMonthlySpend"] = (
        df["TotalCharges"] / safe_tenure
    ).fillna(0)

    # Internet service
    df["HasInternet"] = (
        df["InternetService"] != "No"
    ).astype(int)

    # Streaming service
    df["HasStreaming"] = (
        (df["StreamingTV"] == "Yes") |
        (df["StreamingMovies"] == "Yes")
    ).astype(int)

    # Early customer lifecycle
    df["IsNewCustomer"] = (
        df["tenure"] <= 6
    ).astype(int)

    return df


class CustomerFeatureEngineer(
    BaseEstimator,
    TransformerMixin
):
    """
    Scikit-learn compatible feature transformer.
    """

    def fit(self, X, y=None):

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        return engineer_features(X)

    def get_feature_names_out(
        self,
        input_features=None
    ):

        if input_features is None:
            input_features = self.feature_names_in_

        return np.asarray(
            list(input_features)
            + ENGINEERED_FEATURES,
            dtype=object
        )