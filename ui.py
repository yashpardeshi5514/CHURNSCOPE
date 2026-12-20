"""Shared frontend design and report helpers. No model training here."""
from pathlib import Path
from html import escape
import json
import math

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
PALETTE = {"mint": "#BEDEFF", "cream": "#ECE5C7",
           "sand": "#CDC2AE", "teal": "#00105B"}

CSS = """
<style>
.stApp {background:#f8f8f4;}
[data-testid="stHeader"] {background:rgba(248,248,244,.92);}
.block-container {max-width:1440px;padding-top:2.5rem;padding-bottom:2rem;}
[data-testid="stSidebar"] {background:#BEDEFF;border-right:1px solid #a9c5c3;}
[data-testid="stSidebarNav"] a {border-radius:10px;margin:.2rem .45rem;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background:#00105B;color:white;}
[data-testid="stSidebarNav"] a[aria-current="page"] span {color:white;}
h1,h2,h3 {letter-spacing:-.035em;color:#153a40;}
[data-testid="stMetric"] {background:white;border:1px solid #e0e4dd;border-radius:16px;
    padding:1rem 1.15rem;min-height:105px;}
[data-testid="stMetricLabel"] {color:#52696b;}
[data-testid="stMetricValue"] {color:#00105B;font-size:1.8rem;font-weight:700;}
[data-testid="stForm"] {border:1px solid #dce5e0;background:white;border-radius:16px;padding:1.2rem;}
[data-testid="stFormSubmitButton"] button, .stButton button[kind="primary"] {
   background:#00105B;color:#fff;border:1px solid #00105B;border-radius:10px;
   font-weight:700;min-height:46px;}
[data-testid="stFormSubmitButton"] button:hover,.stButton button[kind="primary"]:hover {
   background:#0d5260;color:white;border-color:#0d5260;}
[data-testid="stWidgetLabel"] p {font-weight:600;font-size:.88rem;}
div[data-baseweb="select"]>div,div[data-baseweb="input"]{background:#f8f8f4;border-radius:9px;}
.cs-brand {font-size:1.12rem;letter-spacing:.055em;font-weight:850;color:#00105B;
   margin-bottom:12px;display:flex;gap:10px;align-items:center;}
.cs-logo {display:inline-grid;place-items:center;font-size:1.15rem;background:#00105B;
  color:#fff;width:34px;height:34px;border-radius:11px;}
.cs-hero {background:#00105B;color:white;border-radius:20px;padding:30px 34px;
    display:flex;justify-content:space-between;align-items:center;gap:24px;margin:0 0 20px;}
.cs-hero h1 {color:white;margin:0;padding:0;font-size:clamp(1.85rem,4vw,3rem);line-height:1.12;}
.cs-hero p {color:#e0efed;margin:12px 0 0;line-height:1.6;max-width:630px;font-size:1rem;}
.cs-hero-aside{background:#BEDEFF;color:#153a40;padding:18px 22px;border-radius:14px;min-width:165px;}
.cs-hero-aside small{display:block;color:#3c6266;font-size:.77rem;margin-bottom:6px;}
.cs-hero-aside strong{font-size:1.1rem;line-height:1.3;}
.cs-card {background:#fff;border:1px solid #e0e4dd;border-radius:16px;padding:20px;margin-bottom:16px;}
.cs-card h3{font-size:1.12rem;margin:0 0 8px;padding:0;}
.cs-muted{color:#52696b;font-size:.86rem;line-height:1.6;}
.cs-row{display:flex;align-items:center;justify-content:space-between;gap:10px;
    font-size:.88rem;color:#153a40;margin:13px 0 6px;}
.cs-track{height:10px;background:#edf1eb;border-radius:8px;overflow:hidden;}
.cs-track span{display:block;height:100%;border-radius:8px;background:#00105B;}
.cs-split{display:flex;height:14px;border-radius:10px;overflow:hidden;margin:20px 0;}
.cs-split span:nth-child(1){background:#BEDEFF;}
.cs-split span:nth-child(2){background:#00105B;}
.cs-legend{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:.85rem;}
.cs-dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;}
.cs-ring{width:176px;height:176px;border-radius:50%;display:grid;place-items:center;margin:18px auto;}
.cs-ring-center{width:145px;height:145px;border-radius:50%;background:white;
    display:flex;flex-direction:column;align-items:center;justify-content:center;}
.cs-ring-center strong{font-size:2.25rem;letter-spacing:-.05em;color:#153a40;}
.cs-ring-center small{font-size:.77rem;color:#52696b;}
.cs-result{text-align:center;}
.cs-pill{display:inline-block;padding:6px 13px;border-radius:99px;font-weight:720;font-size:.84rem;}
.cs-action{border-left:3px solid #00105B;background:#e8f0ed;padding:11px 14px;
    border-radius:0 10px 10px 0;margin:9px 0;font-size:.9rem;line-height:1.5;}
.cs-insight{background:white;border:1px solid #e0e4dd;border-radius:15px;padding:19px 22px;margin-bottom:12px;}
.cs-insight h3{margin:0 0 8px;padding:0;font-size:1.1rem;}
.cs-insight p{margin:0 0 10px;color:#365459;line-height:1.55;}
.cs-insight .cs-action{margin-bottom:0;}
.cs-matrix {display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0;}
.cs-cell{padding:17px 12px;border-radius:11px;background:#BEDEFF;text-align:center;}
.cs-cell.error{background:#ece5c7;}
.cs-cell strong{display:block;font-size:1.65rem;color:#153a40;}
.cs-cell small{display:block;font-size:.78rem;color:#365459;}
@media(max-width:760px){.block-container{padding-top:1.4rem;}
   .cs-hero{display:block;padding:24px;}
   .cs-hero-aside{margin-top:18px;min-width:0;}}
</style>
"""


def setup(
    title,
    description,
    aside_label=None,
    aside_value=None
):

    st.set_page_config(
        page_title=f"{title} | CHURNSCOPE",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown(CSS, unsafe_allow_html=True)

    # Custom sidebar styling
    st.markdown("""
    <style>

        /* Hide default Streamlit navigation */
        [data-testid="stSidebarNav"] {
            display: none !important;
        }

        /* Sidebar background */
        [data-testid="stSidebar"] {
            background-color: #BEDEFF;
            border-right: 1px solid #A9C5C3;
        }

        /* SENTINEL heading */
        .sentinel-brand {
            font-size: 27px;
            font-weight: 900;
            letter-spacing: 3px;
            color: #00105B;
            text-align: center;
            padding: 10px 0 28px 0;
        }

        /* Navigation cards */
        [data-testid="stSidebar"]
        [data-testid="stPageLink"] a {
            background-color: #F8F8F4;
            color: #153A40;
            border: 1px solid #A9C5C3;
            border-radius: 12px;
            padding: 15px 16px;
            margin-bottom: 10px;
            font-size: 15px;
            font-weight: 600;
            transition: all 0.2s ease;
        }

        /* Hover effect */
        [data-testid="stSidebar"]
        [data-testid="stPageLink"] a:hover {
            background-color: #00105B;
            color: #FFFFFF;
            border-color: #00105B;
            transform: translateX(3px);
        }

        /* Active page card */
        [data-testid="stSidebar"]
        [data-testid="stPageLink"]
        a[aria-current="page"] {
            background-color: #00105B;
            color: #FFFFFF;
            border-color: #00105B;
            font-weight: 700;
        }

        [data-testid="stSidebar"]
        [data-testid="stPageLink"] a:hover span,

        [data-testid="stSidebar"]
        [data-testid="stPageLink"]
        a[aria-current="page"] span {
            color: #FFFFFF;
        }

    </style>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:

        st.markdown(
            '<div class="sentinel-brand">CHURNSCOPE</div>',
            unsafe_allow_html=True
        )

        st.page_link(
            "Home.py",
            label="Home",
            icon=":material/home:"
        )

        st.page_link(
            "pages/1_Churn_Prediction.py",
            label="Churn Prediction",
            icon=":material/psychology:"
        )

        st.page_link(
            "pages/2_Model_Performance.py",
            label="Model Performance",
            icon=":material/monitoring:"
        )

        st.page_link(
            "pages/3_Business_Insights.py",
            label="Business Insights",
            icon=":material/insights:"
        )

    # Existing page header
    aside = ""

    if aside_value is not None:

        aside = (
            f'<div class="cs-hero-aside">'
            f'<small>{escape(str(aside_label))}</small>'
            f'<strong>{escape(str(aside_value))}</strong>'
            f'</div>'
        )

    st.markdown(
        f"""
        <div class="cs-hero">
            <div>
                <h1>{escape(title)}</h1>
                <p>{escape(description)}</p>
            </div>
            {aside}
        </div>
        """,
        unsafe_allow_html=True
    )


@st.cache_data
def read_json(relative_path):
    try:
        return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data
def read_csv(relative_path):
    try:
        return pd.read_csv(ROOT / relative_path)
    except (OSError, ValueError):
        return pd.DataFrame()


def metric_cards(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def percent(value):
    try:
        return f"{float(value):.2%}" if math.isfinite(float(value)) else "—"
    except (ValueError, TypeError):
        return "—"


def count(value):
    try:
        return f"{int(value):,}"
    except (ValueError, TypeError, OverflowError):
        return "—"


def feature_bars(frame):
    if frame.empty or not {"Feature", "Importance"}.issubset(frame.columns):
        st.info("Feature importance report is unavailable. Run the evaluation notebook to generate it.")
        return
    frame = frame.sort_values("Importance", ascending=False).head(5)
    names = {"Contract":"Contract type", "tenure":"Tenure",
             "InternetService":"Internet service", "MonthlyCharges":"Monthly charges",
             "OnlineSecurity":"Online security"}
    bar_card("Top predictive features", "Mean decrease in test ROC-AUC after shuffling a feature.",
             [(names.get(row.Feature, row.Feature), float(row.Importance), f"{row.Importance:.4f}")
              for row in frame.itertuples()], footer="Global importance only; it does not explain a single prediction.")


def bar_card(title, subtitle, rows, maximum=None, footer=""):
    if not rows:
        return
    maximum = max(float(maximum or 0), max(r[1] for r in rows), 1e-10)
    html = f'<div class="cs-card"><h3>{escape(title)}</h3><div class="cs-muted">{escape(subtitle)}</div>'
    for name, v, label in rows:
        width = min(100, max(0, float(v)/maximum*100))
        html += (f'<div class="cs-row"><span>{escape(str(name))}</span><strong>{escape(str(label))}</strong></div>'
                 f'<div class="cs-track"><span style="width:{width:.2f}%"></span></div>')
    if footer:
        html += f'<p class="cs-muted" style="margin-bottom:0">{escape(footer)}</p>'
    st.markdown(html + '</div>', unsafe_allow_html=True)


def report_bars(filename, column, title):
    data = read_csv("reports/eda/" + filename)
    if data.empty or not {column, "Churn_Rate"}.issubset(data.columns):
        st.info(f"{title} report unavailable.")
        return
    rows = [(row[column], float(row["Churn_Rate"]), f"{row['Churn_Rate']:.2f}%")
            for _, row in data.iterrows()]
    bar_card(title, "Observed churn rate by customer segment", rows, maximum=100)


def footer():
    st.divider()
