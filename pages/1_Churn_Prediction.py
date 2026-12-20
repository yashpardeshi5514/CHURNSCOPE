"""Live inference using the existing CHURNSCOPE model."""
from html import escape
import joblib
import pandas as pd
import streamlit as st
from ui import ROOT, setup, read_json, footer, percent
from src.evaluate import get_risk_level

setup("Churn prediction", "Enter a customer's account, subscription and billing information.",
      "Output", "Estimated churn risk")

@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "churnscope_model.joblib")

try:
    model = load_model()
    metadata = read_json("models/model_metadata.json")
    config = read_json("models/deployment_config.json")
    threshold = float(config["decision_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid decision threshold.")
    positive_index = list(model.classes_).index(1)
    schema = metadata["original_input_features"]
except Exception as error:
    st.error(f"Unable to load model artifacts: {error}")
    st.stop()


def retention_actions(customer, prediction):
    if not prediction:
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


form_col, result_col = st.columns([1.55, 1], gap="large")
with form_col:
    st.subheader("Customer details")
    with st.form("customer_prediction"):
        st.markdown("#### Account profile")
        a, b = st.columns(2)
        with a:
            gender = st.selectbox("Gender", ["Male", "Female"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", 0, 72, 12)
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
        st.caption("Add-ons are treated as unavailable if their base service is not subscribed.")
        st.markdown("#### Billing information")
        a, b = st.columns(2)
        with a:
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            monthly = st.number_input("Monthly charges ($)", 0.0, 150.0, 70.0, 1.0)
        with b:
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                    "Bank transfer (automatic)", "Credit card (automatic)"])
            total = st.number_input("Total charges ($)", 0.0, 10000.0, 840.0, 10.0)
        submitted = st.form_submit_button("Predict customer churn", use_container_width=True)

    if submitted:
        st.session_state.pop("cs_prediction", None)
        if phone == "No":
            multiple_lines = "No phone service"
        if internet == "No":
            security = backup = device = support = tv = movies = "No internet service"
        if tenure == 0 and total != 0:
            st.error("Total charges must be zero for a customer with zero tenure.")
        elif phone == "No" and internet == "No":
            st.error("Select at least one active base service.")
        else:
            customer = {
                "gender": gender, "SeniorCitizen": int(senior == "Yes"),
                "Partner": partner, "Dependents": dependents, "tenure": tenure,
                "PhoneService": phone, "MultipleLines": multiple_lines,
                "InternetService": internet, "OnlineSecurity": security,
                "OnlineBackup": backup, "DeviceProtection": device,
                "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies,
                "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": total,
            }
            try:
                frame = pd.DataFrame([customer])[schema]
                probability = float(model.predict_proba(frame)[0, positive_index])
                risk = get_risk_level(probability)
                prediction = int(probability >= threshold)
                st.session_state["cs_prediction"] = dict(
                    probability=probability, risk=risk, prediction=prediction,
                    actions=retention_actions(customer, prediction), customer=frame)
            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")

with result_col:
    st.subheader("Prediction results")
    st.caption(f"{metadata.get('model_name', 'Trained model')} · Decision threshold {threshold:.0%}")
    result = st.session_state.get("cs_prediction")
    if result is None:
        st.markdown('''<div class="cs-card cs-result">
        <div class="cs-ring" style="background:#e5ece9"><div class="cs-ring-center">
        <strong>—</strong><small>Churn estimate</small></div></div>
        <h3>Ready to predict</h3><div class="cs-muted">Complete the form to assess a customer’s churn risk.</div>
        </div>''', unsafe_allow_html=True)
    else:
        p, risk = result["probability"], result["risk"]
        bg = {"Low":"#BEDEFF", "Moderate":"#ece5c7", "High":"#cdc2ae",
              "Critical":"#00105B"}.get(risk, "#BEDEFF")
        fg = "#fff" if risk == "Critical" else "#153a40"
        label = "Churn" if result["prediction"] else "Retained"
        note = "Flagged for retention review" if result["prediction"] else "Not flagged at the current threshold"
        st.markdown(f'''<div class="cs-card cs-result">
        <div class="cs-ring" style="background:conic-gradient(#00105B {p*100:.3f}%,#e5ece9 0)">
        <div class="cs-ring-center"><strong>{p:.1%}</strong><small>Churn probability</small></div></div>
        <span class="cs-pill" style="background:{bg};color:{fg}">{escape(risk)} risk</span>
        <h3 style="margin-top:14px">Predicted outcome: {label}</h3>
        <div class="cs-muted">{note}</div></div>''', unsafe_allow_html=True)
        st.markdown("#### Suggested retention actions")
        for action in result["actions"]:
            st.markdown(f'<div class="cs-action">{escape(action)}</div>', unsafe_allow_html=True)
        with st.expander("View customer input"):
            st.dataframe(result["customer"], hide_index=True, use_container_width=True)
    st.caption("Probability estimates may be imperfectly calibrated. Risk categories and the decision threshold are separate policies. Suggestions are rule-based, not individual model explanations.")
footer()
