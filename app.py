"""CHURNSCOPE overview — run with python -m streamlit run app.py."""
import streamlit as st
from ui import setup, read_json, read_csv, metric_cards, report_bars, count, footer

setup("Customer overview", "Explore churn patterns across the telecom customer base.",
      "Dataset", "IBM Telco Customer Churn")

summary = read_json("reports/eda/eda_summary.json")
if not summary:
    st.info("EDA summary not found. Run notebooks/03_exploratory_data_analysis.ipynb to regenerate it.")

rate = summary.get("overall_churn_rate")
rate_text = f"{float(rate):.2f}%" if rate is not None else "—"
metric_cards([
    ("Total customers", count(summary.get("total_customers"))),
    ("Retained customers", count(summary.get("retained_customers"))),
    ("Churned customers", count(summary.get("churned_customers"))),
    ("Observed churn rate", rate_text),
])

left, right = st.columns([1, 1.25], gap="large")
with left:
    if rate is not None:
        retained = 100 - float(rate)
        st.markdown(f'''
        <div class="cs-card">
          <h3>Customer distribution</h3>
          <div class="cs-muted">Historical records, not live predictions</div>
          <div style="font-size:2.5rem;font-weight:750;color:#116a7b;margin-top:14px">{rate_text}</div>
          <div class="cs-muted">Observed churn</div>
          <div class="cs-split"><span style="width:{retained:.3f}%"></span><span style="width:{float(rate):.3f}%"></span></div>
          <div class="cs-legend"><span><i class="cs-dot" style="background:#c2dedc"></i>Retained {retained:.2f}%</span>
          <span><i class="cs-dot" style="background:#116a7b"></i>Churned {float(rate):.2f}%</span></div>
        </div>''', unsafe_allow_html=True)
    report_bars("tenure_analysis.csv", "TenureGroup", "Churn by tenure")
with right:
    report_bars("contract_analysis.csv", "Contract", "Churn by contract")
    report_bars("payment_analysis.csv", "PaymentMethod", "Churn by payment method")

st.markdown("### Explore CHURNSCOPE")
a, b, c = st.columns(3)
with a:
    st.markdown("**Churn prediction**")
    st.caption("Estimate risk using the trained customer model.")
    st.page_link("pages/1_Churn_Prediction.py", label="Open predictor")
with b:
    st.markdown("**Model performance**")
    st.caption("Review evaluation metrics and feature importance.")
    st.page_link("pages/2_Model_Performance.py", label="Review model")
with c:
    st.markdown("**Business insights**")
    st.caption("Explore retention recommendations backed by analysis.")
    st.page_link("pages/3_Business_Insights.py", label="View insights")
footer()
