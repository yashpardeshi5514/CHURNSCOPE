"""Business recommendations derived from existing analysis reports."""
from html import escape
import streamlit as st
from ui import setup, read_json, read_csv, report_bars, footer

setup("Business insights", "Use observed customer patterns to guide retention review.")
insights = read_csv("reports/eda/business_insights.csv")
if insights.empty:
    st.info("Business insights report is unavailable. Run the EDA notebook to generate it.")
else:
    st.caption("Dataset-supported findings and suggested retention interventions.")
    for _, row in insights.iterrows():
        category = escape(str(row.get("category", "Customer analysis")))
        finding = escape(str(row.get("finding", "")))
        action = escape(str(row.get("recommendation", "")))
        st.markdown(f'<div class="cs-insight"><h3>{category}</h3><p>{finding}</p>'
                    f'<div class="cs-action"><strong>Recommended action:</strong> {action}</div></div>',
                    unsafe_allow_html=True)

report_bars("internet_analysis.csv", "InternetService", "Churn by internet service")
st.info("Use these findings to prioritize customer conversations, not to make automatic service or pricing decisions. Proposed interventions have not been proven to reduce churn.")
footer()
