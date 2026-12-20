"""
CHURNSCOPE - Data Cleaning Module

Provides reusable functions for cleaning,
validating and saving customer churn data.
"""

from pathlib import Path

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "telco_churn.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_data.csv"
)


EXPECTED_CATEGORIES = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
}


def load_data(file_path=RAW_DATA_PATH):
    """Load the original customer churn dataset."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


def clean_whitespace(df):
    """Remove unnecessary whitespace."""

    df = df.copy()

    df.columns = df.columns.str.strip()

    string_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in string_columns:
        df[column] = df[column].str.strip()

    return df


def handle_total_charges(df):
    """Convert and correct TotalCharges values."""

    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    mask = (
        df["TotalCharges"].isna() &
        (df["tenure"] == 0)
    )

    df.loc[mask, "TotalCharges"] = 0.0

    return df


def remove_duplicates(df):
    """Remove exact duplicate customer records."""

    return df.drop_duplicates().reset_index(drop=True)


def encode_target(df):
    """Encode the Churn target as binary labels."""

    df = df.copy()

    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    if df["Churn"].isna().any():
        raise ValueError("Invalid target labels detected.")

    df["Churn"] = df["Churn"].astype(int)

    return df


def validate_data(df):
    """Validate cleaned customer data."""

    required_columns = {
        "customerID",
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
        *EXPECTED_CATEGORIES.keys()
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.isna().any().any():
        raise ValueError(
            "Missing values detected in cleaned data."
        )

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        if df[column].str.strip().eq("").any():
            raise ValueError(
                f"Blank values detected in {column}."
            )

    if df.duplicated().any():
        raise ValueError("Duplicate rows detected.")

    if not df["customerID"].is_unique:
        raise ValueError("Duplicate customer IDs detected.")

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numerical_columns:

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"Invalid data type in {column}."
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"Negative values detected in {column}."
            )

    if not df["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("Invalid SeniorCitizen values.")

    if set(df["Churn"].unique()) != {0, 1}:
        raise ValueError("Invalid target distribution.")

    for column, allowed_values in EXPECTED_CATEGORIES.items():

        if not df[column].isin(allowed_values).all():
            raise ValueError(
                f"Invalid categories in {column}."
            )

    invalid_phone = (
        (
            (df["PhoneService"] == "No") &
            (df["MultipleLines"] != "No phone service")
        ) |
        (
            (df["PhoneService"] == "Yes") &
            (df["MultipleLines"] == "No phone service")
        )
    )

    if invalid_phone.any():
        raise ValueError("Inconsistent phone service data.")

    internet_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    for column in internet_features:

        invalid_internet = (
            (
                (df["InternetService"] == "No") &
                (df[column] != "No internet service")
            ) |
            (
                (df["InternetService"] != "No") &
                (df[column] == "No internet service")
            )
        )

        if invalid_internet.any():
            raise ValueError(
                f"Inconsistent internet service data: {column}"
            )

    return True


def clean_data(df):
    """Execute the complete data cleaning workflow."""

    df = clean_whitespace(df)

    df = handle_total_charges(df)

    df = remove_duplicates(df)

    df = encode_target(df)

    validate_data(df)

    return df


def save_data(df, file_path=PROCESSED_DATA_PATH):
    """Save cleaned data to a CSV file."""

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        file_path,
        index=False
    )

    return file_path


def main():
    """Run the complete preprocessing workflow."""

    print("=" * 55)
    print("CHURNSCOPE - DATA PREPROCESSING")
    print("=" * 55)

    raw_df = load_data()

    print(f"Original shape: {raw_df.shape}")

    cleaned_df = clean_data(raw_df)

    print(f"Cleaned shape: {cleaned_df.shape}")

    output_path = save_data(cleaned_df)

    print("Data validation: PASSED")

    print(
        f"Missing values: "
        f"{cleaned_df.isna().sum().sum()}"
    )

    print(f"Saved to: {output_path}")

    print("=" * 55)


if __name__ == "__main__":
    main()