import pandas as pd
import pytest

from src.preprocessing import (
    load_data,
    clean_data,
    validate_data,
    handle_total_charges
)


@pytest.fixture(scope="module")
def cleaned_data():

    raw_df = load_data()

    return clean_data(raw_df)


def test_no_missing_values(cleaned_data):

    assert cleaned_data.isna().sum().sum() == 0


def test_no_duplicate_rows(cleaned_data):

    assert cleaned_data.duplicated().sum() == 0


def test_unique_customer_ids(cleaned_data):

    assert cleaned_data["customerID"].is_unique


def test_total_charges_numeric(cleaned_data):

    assert pd.api.types.is_numeric_dtype(
        cleaned_data["TotalCharges"]
    )


def test_valid_target_labels(cleaned_data):

    assert set(
        cleaned_data["Churn"].unique()
    ) == {0, 1}


def test_non_negative_charges(cleaned_data):

    assert (
        cleaned_data["TotalCharges"] >= 0
    ).all()


def test_complete_validation(cleaned_data):

    assert validate_data(cleaned_data)


def test_zero_tenure_imputation():

    sample = pd.DataFrame({
        "tenure": [0, 5, 10],
        "TotalCharges": [" ", "250.50", "600"]
    })

    result = handle_total_charges(sample)

    assert result.loc[0, "TotalCharges"] == 0.0

    assert result.loc[1, "TotalCharges"] == 250.50


def test_unexpected_missing_charge_rejected(cleaned_data):

    invalid_df = cleaned_data.copy()

    invalid_df.loc[0, "TotalCharges"] = float("nan")

    with pytest.raises(ValueError):
        validate_data(invalid_df)