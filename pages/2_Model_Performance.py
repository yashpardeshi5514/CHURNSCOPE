"""Evaluation summary from existing model and report artifacts."""
import streamlit as st
from ui import setup, read_json, read_csv, metric_cards, percent, count, feature_bars, footer

setup("Model performance", "Review held-out classification performance, model selection and feature importance.")

metadata = read_json("models/model_metadata.json")
metrics = metadata.get("test_metrics_default", {})
if not metrics:
    st.info("Evaluation results are missing. Run notebooks/06_model_evaluation.ipynb.")

st.markdown(f"**Selected model:** {metadata.get('model_name', 'Unavailable')} · "
            f"**Feature set:** {metadata.get('feature_set', '—')} · "
            f"**Configuration:** {metadata.get('configuration', '—')}")
st.caption(f"Held-out test set · {count(metadata.get('testing_samples'))} records · Standard decision threshold: {percent(metrics.get('Threshold'))}")

metric_cards([(label, percent(metrics.get(key))) for label, key in [
    ("Accuracy","Accuracy"), ("Precision","Precision"), ("Recall","Recall"),
    ("F1-score","F1"), ("ROC-AUC","ROC_AUC")]])

left, right = st.columns(2, gap="large")
with left:
    if metrics:
        st.markdown(f'''
        <div class="cs-card"><h3>Confusion matrix</h3>
        <div class="cs-muted">Rows: actual customer status · Columns: predicted status</div>
        <div class="cs-matrix">
          <div class="cs-cell"><small>Actual retained / Pred. retained</small><strong>{count(metrics.get("TN"))}</strong><small>True negative</small></div>
          <div class="cs-cell error"><small>Actual retained / Pred. churn</small><strong>{count(metrics.get("FP"))}</strong><small>False positive</small></div>
          <div class="cs-cell error"><small>Actual churn / Pred. retained</small><strong>{count(metrics.get("FN"))}</strong><small>False negative</small></div>
          <div class="cs-cell"><small>Actual churn / Pred. churn</small><strong>{count(metrics.get("TP"))}</strong><small>True positive</small></div>
        </div><p class="cs-muted">False alarms may waste outreach resources. Missed churners represent lost opportunities for retention.</p></div>
        ''', unsafe_allow_html=True)
with right:
    feature_bars(read_csv("reports/evaluation/feature_importance.csv"))

st.subheader("Model comparison")
comparison = read_csv("reports/training/model_comparison.csv")
if comparison.empty:
    comparison = read_csv("reports/training/script_model_comparison.csv")
if not comparison.empty:
    columns = [c for c in ["Model","Feature_Set","Accuracy","Precision","Recall","F1","ROC_AUC","Overfitting_Gap"] if c in comparison.columns]
    st.caption("Mean training cross-validation scores; these are not test results.")
    st.dataframe(comparison[columns].round(4), hide_index=True, use_container_width=True)
else:
    st.info("Model comparison report unavailable.")
st.caption("The final model should be selected by cross-validation ROC-AUC, not by accuracy alone. A training–validation score gap may indicate overfitting.")
footer()
