"""CHURNSCOPE — Streamlit prediction interface."""
from pathlib import Path
import json
from html import escape

import joblib
import pandas as pd
import streamlit as st

from src.evaluate import get_risk_level

st.set_page_config(page_title="CHURNSCOPE | Customer Intelligence",
                   page_icon="◉", layout="wide")

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

st.markdown("""
<style>
.stApp { background: #f5f7f8; }
[data-testid="stHeader"] {background: rgba(245,247,248,.94);}
.block-container {max-width: 1500px; padding-top: 2.4rem; padding-bottom: 2rem;}
h1,h2,h3 {letter-spacing: -.035em;}
[data-testid="stMetric"] {
    background: #fff; border: 1px solid #e2e7ea; padding: 1.05rem 1.15rem;
    border-radius: 14px; min-height: 110px;
}
[data-testid="stMetricValue"] {font-size: 1.65rem; font-weight: 700;}
[data-testid="stMetricLabel"] {color: #52616d;}
[data-testid="stForm"] {
    background: #fff; border: 1px solid #e2e7ea; border-radius: 16px;
    padding: 1.2rem 1.35rem;
}
[data-testid="stFormSubmitButton"] button {
    background: #fed41a; color: #17221d; border: 1px solid #e4bc04;
    border-radius: 10px; font-weight: 750; min-height: 48px;
}
[data-testid="stFormSubmitButton"] button:hover {
    background: #f4c807; color: #17221d; border-color: #caa500;
}
[data-testid="stWidgetLabel"] p {font-weight: 600; font-size: .88rem;}
div[data-baseweb="select"] > div, div[data-baseweb="input"] {
    border-radius: 9px;
}
.cs-hero {background:#142a26; color:#fff; border-radius:20px; padding: 30px 32px;
    display:flex; align-items:center; justify-content:space-between; gap:24px;
    margin-bottom: 24px; overflow:hidden;}
.cs-brand {display:flex; align-items:center; gap:11px; font-size: .95rem;
    font-weight:800; letter-spacing:.085em; color:#fff;}
.cs-mark {display:inline-flex; align-items:center; justify-content:center;
    width:34px;height:34px;border-radius:10px;background:#fed41a;color:#142a26;
    font-size:20px;font-weight:900;}
.cs-hero h1 {font-size:clamp(2rem,4vw,3.1rem); line-height:1.05;
    color:#fff; padding:0; margin:16px 0 10px;}
.cs-hero p {max-width:580px;color:#cfdbd6;font-size:1rem;margin:0;line-height:1.6;}
.cs-model {min-width:180px; border-left:1px solid #48665c; padding-left:24px;}
.cs-model .label {color:#b7cbc2;font-size:.78rem;margin-bottom:5px;}
.cs-model .name {font-size:1.15rem;font-weight:700;color:#fff;}
.cs-model .status {color:#fed41a;font-size:.8rem;margin-top:10px;}
.cs-card {background:#fff;border:1px solid #e2e7ea;border-radius:16px;
    padding:22px;margin-bottom:16px;}
.cs-card h3 {margin:0 0 6px;padding:0;font-size:1.12rem;color:#182b25;}
.cs-muted {font-size:.85rem;color:#65747a;line-height:1.55;}
.cs-ring {width:154px;height:154px;border-radius:50%;display:grid;place-items:center;
    margin:22px auto 16px;}
.cs-ring-center {background:#fff;width:126px;height:126px;border-radius:50%;
    display:flex;flex-direction:column;align-items:center;justify-content:center;}
.cs-ring-center strong {font-size:2rem;letter-spacing:-.05em;color:#182b25;}
.cs-ring-center small {font-size:.75rem;color:#65747a;}
.cs-pill {display:inline-block;padding:5px 12px;border-radius:99px;font-weight:700;
    font-size:.8rem;}
.cs-result {text-align:center;}
.cs-result p {font-size:.88rem;line-height:1.5;margin:12px 0 0;color:#52616d;}
.cs-row {display:flex;justify-content:space-between;align-items:center;gap:8px;
    font-size:.83rem;color:#263b35;margin:12px 0 4px;}
.cs-track {height:7px;background:#edf1ef;border-radius:8px;overflow:hidden;}
.cs-track span {display:block;height:100%;background:#008f83;border-radius:8px;}
.cs-action {border-left:3px solid #39ac00;background:#f4f8f3;
    border-radius:0 9px 9px 0;padding:10px 12px;margin:9px 0;font-size:.9rem;
    line-height:1.45;color:#23382b;}
@media(max-width:780px) {
    .block-container {padding-top:1.2rem;}
    .cs-hero {padding:23px;display:block;}
    .cs-model {border-left:none;border-top:1px solid #48665c;
        padding:16px 0 0;margin-top:20px;}
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    # Load only the trusted model shipped with this project.
    return joblib.load(MODELS / "churnscope_model.joblib")


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    config = load_json(MODELS / "deployment_config.json")
    metadata = load_json(MODELS / "model_metadata.json")
    threshold = float(config["decision_threshold"])
    metrics = metadata["test_metrics_default"]
    positive_index = list(model.classes_).index(1)
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid decision threshold.")
except Exception as error:
    st.error(f"Unable to load model artifacts: {error}")
    st.stop()


def recommendations(customer, prediction):
    if prediction == 0:
        return ["Maintain service quality and monitor customer satisfaction."]
    actions = []
    if customer["Contract"] == "Month-to-month":
        actions.append("Discuss suitable long-term contract options.")
    if customer["tenure"] <= 6:
        actions.append("Provide personalized onboarding and follow-up.")
    if customer["PaymentMethod"] == "Electronic check":
        actions.append("Offer convenient automatic payment options.")
    if customer["TechSupport"] == "No" and customer["InternetService"] != "No":
        actions.append("Offer technical support and service assistance.")
    if customer["MonthlyCharges"] >= 70:
        actions.append("Review subscription pricing and available plans.")
    return actions or ["Conduct a customer satisfaction review."]


st.markdown(f"""
<div class="cs-hero">
    <div>
        <div class="cs-brand"><span class="cs-mark">C</span> CHURNSCOPE</div>
        <h1>Customer churn intelligence.</h1>
        <p>Assess customer churn risk and identify opportunities for retention.</p>
    </div>
    <div class="cs-model">
        <div class="label">Prediction model</div>
        <div class="name">{escape(str(metadata["model_name"]))}</div>
        <div class="status">● Model loaded</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.caption("HELD-OUT TEST PERFORMANCE · STANDARD THRESHOLD 50%")
for column, (label, key) in zip(st.columns(4), [
    ("Accuracy", "Accuracy"), ("Precision", "Precision"),
    ("Recall", "Recall"), ("ROC-AUC", "ROC_AUC")
]):
    column.metric(label, f"{float(metrics[key]):.2%}")

st.caption(f"F1-score: {float(metrics['F1']):.2%}  •  Live decision threshold: {threshold:.0%}")
st.divider()

form_col, result_col = st.columns([1.72, 1], gap="large")

with form_col:
    st.subheader("Customer profile")
    st.caption("Enter the customer’s current subscription details.")
    with st.form("customer_prediction_form"):
        st.markdown("#### Account details")
        a, b = st.columns(2)
        with a:
            gender = st.selectbox("Gender", ["Male", "Female"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
        with b:
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        st.markdown("#### Subscribed services")
        a, b = st.columns(2)
        with a:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple lines", ["No", "Yes"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["No", "Yes"])
            backup = st.selectbox("Online backup", ["No", "Yes"])
        with b:
            device = st.selectbox("Device protection", ["No", "Yes"])
            support = st.selectbox("Technical support", ["No", "Yes"])
            tv = st.selectbox("Streaming TV", ["No", "Yes"])
            movies = st.selectbox("Streaming movies", ["No", "Yes"])
        st.caption("Add-on services are treated as unavailable when their base service is not subscribed.")
        st.markdown("#### Billing")
        a, b = st.columns(2)
        with a:
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            monthly = st.number_input("Monthly charges ($)", 0.0, 150.0, 70.0, 1.0)
        with b:
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            total = st.number_input("Total charges ($)", 0.0, 10000.0, 840.0, 10.0)
        submitted = st.form_submit_button("Predict customer churn", use_container_width=True)


    if submitted:
        # Clear an earlier result if the new submission is invalid.
        st.session_state.pop("churnscope_result", None)
        if phone == "No":
            multiple_lines = "No phone service"
        if internet == "No":
            security = backup = device = support = tv = movies = "No internet service"

        if tenure == 0 and total != 0:
            st.error("Total charges must be zero for a customer with zero tenure.")
        elif phone == "No" and internet == "No":
            st.error("The customer must have at least one active base service.")
        else:
            customer = {
                "gender": gender, "SeniorCitizen": int(senior == "Yes"),
                "Partner": partner, "Dependents": dependents, "tenure": tenure,
                "PhoneService": phone, "MultipleLines": multiple_lines,
                "InternetService": internet, "OnlineSecurity": security,
                "OnlineBackup": backup, "DeviceProtection": device,
                "TechSupport": support, "StreamingTV": tv,
                "StreamingMovies": movies, "Contract": contract,
                "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": total,
            }
            try:
                frame = pd.DataFrame([customer])[metadata["original_input_features"]]
                probability = float(model.predict_proba(frame)[0, positive_index])
                risk = get_risk_level(probability)
                prediction = int(probability >= threshold)
                st.session_state["churnscope_result"] = {
                    "probability": probability, "risk": risk, "prediction": prediction,
                    "actions": recommendations(customer, prediction), "customer": frame,
                }
            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")

with result_col:
    st.subheader("Prediction results")
    st.caption("Based on the saved machine learning pipeline.")
    result = st.session_state.get("churnscope_result")
    if result is None:
        st.markdown("""
        <div class="cs-card cs-result">
            <div class="cs-ring" style="background:#e8eeeb">
                <div class="cs-ring-center"><strong>—</strong><small>Churn estimate</small></div>
            </div>
            <h3>Ready to predict</h3>
            <p>Complete the customer form to see the estimated churn probability and recommended retention actions.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        p = result["probability"]
        risk = result["risk"]
        palette = {
            "Low": ("#008f83", "#e0f3ef"),
            "Moderate": ("#826500", "#fff3bd"),
            "High": ("#b45309", "#ffedd5"),
            "Critical": ("#b91c1c", "#fee2e2"),
        }
        color, soft = palette.get(risk, ("#008f83", "#e0f3ef"))
        outcome = "Churn" if result["prediction"] else "Retained"
        status = ("Flagged for retention review" if result["prediction"]
                  else "Not flagged under current threshold")
        st.markdown(f"""
        <div class="cs-card cs-result">
            <div class="cs-ring" style="background:conic-gradient({color} {p*100:.3f}%, #e8eeeb 0)">
                <div class="cs-ring-center"><strong>{p:.1%}</strong><small>Churn probability</small></div>
            </div>
            <span class="cs-pill" style="background:{soft};color:{color}">{escape(risk)} risk</span>
            <h3 style="margin-top:12px">Predicted outcome: {outcome}</h3>
            <p>{status}<br>Decision threshold: {threshold:.0%}</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("#### Recommended retention actions")
        for action in result["actions"]:
            st.markdown(f'<div class="cs-action">{escape(action)}</div>', unsafe_allow_html=True)
        st.caption("Rule-based suggestions, not proven interventions or individual model explanations.")
        with st.expander("View customer input"):
            st.dataframe(result["customer"], use_container_width=True, hide_index=True)

    importance_path = ROOT / "reports" / "evaluation" / "feature_importance.csv"
    if importance_path.is_file():
        try:
            importance = (pd.read_csv(importance_path)
                          .sort_values("Importance", ascending=False).head(5))
            labels = {"Contract":"Contract type", "tenure":"Customer tenure",
                      "InternetService":"Internet service", "MonthlyCharges":"Monthly charges",
                      "OnlineSecurity":"Online security"}
            maximum = max(float(importance["Importance"].max()), 1e-12)
            rows = []
            for _, row in importance.iterrows():
                value = float(row["Importance"])
                width = max(0, min(100, 100 * value / maximum))
                name = labels.get(row["Feature"], row["Feature"])
                rows.append(f'<div class="cs-row"><span>{escape(str(name))}</span>'
                            f'<strong>{value:.4f}</strong></div>'
                            f'<div class="cs-track"><span style="width:{width:.2f}%"></span></div>')
            st.markdown(
                '<div class="cs-card"><h3>Top predictive features</h3>'
                '<div class="cs-muted">Global permutation importance · mean ROC-AUC decrease</div>'
                + "".join(rows) +
                '<p class="cs-muted" style="margin-top:14px;margin-bottom:0">'
                'Overall model importance, not the reasons for an individual prediction.</p></div>',
                unsafe_allow_html=True,
            )
        except (OSError, ValueError, KeyError):
            st.caption("Feature importance report is unavailable.")

st.divider()
st.caption("Responsible use: Predictions are estimates from historical telecom data, not guaranteed outcomes. "
           "Probabilities may be imperfectly calibrated. Human review is required before retention action.")
st.caption("CHURNSCOPE  ·  Developed by Yash Pardeshi")
