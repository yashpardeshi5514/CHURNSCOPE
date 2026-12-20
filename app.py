
import streamlit as st

# Application configuration
st.set_page_config(
    page_title="CHURNSCOPE",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar
with st.sidebar:
    st.title("CHURNSCOPE")
    st.caption("Customer Intelligence Platform")
    st.divider()

    st.info("Project Status: Development")

    st.markdown("### Technology Stack")
    st.write("Python")
    st.write("Scikit-learn")
    st.write("SHAP")
    st.write("Streamlit")

# Main heading
st.title("CHURNSCOPE")

st.subheader(
    "Intelligent Customer Churn Prediction "
    "& Business Decision Support System"
)

st.write(
    "An end-to-end machine learning platform designed "
    "to identify customers at risk of leaving, explain "
    "churn predictions, and support data-driven "
    "customer retention decisions."
)

st.divider()

# Feature overview
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Customer Analytics")
    st.write(
        "Explore customer behavior and discover "
        "patterns associated with churn."
    )

with col2:
    st.markdown("### Churn Prediction")
    st.write(
        "Predict customer churn using trained "
        "machine learning models."
    )

with col3:
    st.markdown("### Business Insights")
    st.write(
        "Understand prediction factors and generate "
        "customer retention recommendations."
    )

st.divider()

st.success(
    "CHURNSCOPE environment configured successfully!"
)

st.caption(
    "Developed by Yash Pardeshi | AIML Assessment Project"
)
