import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path
from src.evaluate import get_risk_level


# Page configuration
st.set_page_config(
    page_title="CHURNSCOPE",
    page_icon="📊",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "churnscope_model.joblib"

CONFIG_PATH = PROJECT_ROOT / "models" / "deployment_config.json"

METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    config = load_json(CONFIG_PATH)
    metadata = load_json(METADATA_PATH)

except Exception as error:
    st.error(f"Unable to load model artifacts: {error}")
    st.stop()


THRESHOLD = config["decision_threshold"]


# Custom styling
st.markdown("""
<style>

    .stApp {
        background-color: #F8FAFC;
        color: #1E293B;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #FED41A;
        color: #1E293B;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        width: 100%;
        padding: 12px;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px;
    }

</style>
""", unsafe_allow_html=True)


# Header
st.title("CHURNSCOPE")

st.subheader(
    "Intelligent Customer Churn Prediction & Business Decision Support"
)

st.write(
    "Analyze customer information to identify potential "
    "churn risk and support retention decisions."
)

st.divider()


# Model information
col1, col2, col3 = st.columns(3)

col1.metric(
    "Selected Model",
    metadata["model_name"]
)

col2.metric(
    "Test ROC-AUC",
    f"{metadata['test_metrics_default']['ROC_AUC']:.3f}"
)

col3.metric(
    "Decision Threshold",
    f"{THRESHOLD:.0%}"
)


# Customer input form
st.header("Customer Information")

with st.form("customer_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### Customer Profile")

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner",
            ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["No", "Yes"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        contract = st.selectbox(
            "Contract Type",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

    with col2:

        st.markdown("### Subscribed Services")

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes"]
        )

        tech_support = st.selectbox(
            "Technical Support",
            ["No", "Yes"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes"]
        )

    with col3:

        st.markdown("### Billing Information")

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=150.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=10.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )


# Prediction
if submitted:

    # Ensure service consistency
    if phone_service == "No":
        multiple_lines = "No phone service"

    if internet_service == "No":

        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"

    # Input validation
    if tenure == 0 and total_charges != 0:

        st.error(
            "Total charges must be zero for "
            "a customer with zero tenure."
        )

        st.stop()

    if phone_service == "No" and internet_service == "No":

        st.error(
            "The customer must have at least "
            "one active base service."
        )

        st.stop()

    customer_data = pd.DataFrame([{
        "gender": gender,

        "SeniorCitizen":
            1 if senior_citizen == "Yes" else 0,

        "Partner": partner,

        "Dependents": dependents,

        "tenure": tenure,

        "PhoneService": phone_service,

        "MultipleLines": multiple_lines,

        "InternetService": internet_service,

        "OnlineSecurity": online_security,

        "OnlineBackup": online_backup,

        "DeviceProtection": device_protection,

        "TechSupport": tech_support,

        "StreamingTV": streaming_tv,

        "StreamingMovies": streaming_movies,

        "Contract": contract,

        "PaperlessBilling": paperless_billing,

        "PaymentMethod": payment_method,

        "MonthlyCharges": monthly_charges,

        "TotalCharges": total_charges
    }])

    try:

        customer_data = customer_data[
            metadata["original_input_features"]
        ]

        positive_class_index = list(
            model.classes_
        ).index(1)

        probability = float(
            model.predict_proba(customer_data)[
                0, positive_class_index
            ]
        )

        prediction = int(
            probability >= THRESHOLD
        )

        risk_level = get_risk_level(probability)

        st.divider()

        st.header("Prediction Results")

        result1, result2, result3 = st.columns(3)

        result1.metric(
            "Predicted Outcome",
            "Churn" if prediction == 1 else "Retained"
        )

        result2.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        result3.metric(
            "Risk Level",
            risk_level
        )

        st.progress(probability)

        if prediction == 1:

            st.warning(
                "Customer flagged for retention review."
            )

        else:

            st.success(
                "Customer not flagged under the current "
                "decision threshold."
            )

        # Business recommendations
        st.subheader("Recommended Retention Actions")

        recommendations = []

        if prediction == 1:

            if contract == "Month-to-month":
                recommendations.append(
                    "Discuss suitable long-term contract options."
                )

            if tenure <= 6:
                recommendations.append(
                    "Provide personalized onboarding and follow-up."
                )

            if payment_method == "Electronic check":
                recommendations.append(
                    "Offer convenient automatic payment options."
                )

            if (
                tech_support == "No"
                and internet_service != "No"
            ):
                recommendations.append(
                    "Offer technical support and service assistance."
                )

            if monthly_charges >= 70:
                recommendations.append(
                    "Review subscription pricing and available plans."
                )

            if not recommendations:
                recommendations.append(
                    "Conduct a customer satisfaction review."
                )

        else:

            recommendations.append(
                "Maintain service quality and monitor "
                "customer satisfaction."
            )

        for recommendation in recommendations:
            st.write(f"• {recommendation}")

        st.caption(
            "Recommendations are rule-based business suggestions, "
            "not individual model explanations or proven interventions."
        )

        with st.expander("View Customer Input"):

            st.dataframe(
                customer_data,
                use_container_width=True
            )

    except Exception as error:

        st.error(
            f"Prediction could not be completed: {error}"
        )


# Disclaimer
st.divider()

st.info(
    "Disclaimer: CHURNSCOPE is an educational machine learning "
    "decision-support system trained on historical telecom data. "
    "Predicted probabilities may be imperfectly calibrated. "
    "Predictions are not guaranteed customer outcomes and require "
    "human review before business action."
)

st.caption(
    "CHURNSCOPE | Customer Churn Prediction System | "
    "Developed by Yash Pardeshi"
)