import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.base import clone


# ---------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Superstore Analysis & Profit Loss Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------
# PLOTLY THEME  (applies the new palette / font to every chart)
# ---------------------------------------------------------------
pio.templates["superstore"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, sans-serif", color="#0F1B2D", size=12),
        colorway=["#1F3A5F", "#B08D57", "#2F7D5B", "#B4443F", "#5B7C99", "#8A9BAE"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(color="#0F1B2D")),
        legend=dict(font=dict(color="#0F1B2D")),
        xaxis=dict(gridcolor="#E6E9EE", linecolor="#C9CFD8", zerolinecolor="#C9CFD8",
                   tickfont=dict(color="#3B4756"), title=dict(font=dict(color="#3B4756")),
                   automargin=True),
        yaxis=dict(gridcolor="#E6E9EE", linecolor="#C9CFD8", zerolinecolor="#C9CFD8",
                   tickfont=dict(color="#3B4756"), title=dict(font=dict(color="#3B4756")),
                   automargin=True),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#C9CFD8",
                        font=dict(family="Inter, sans-serif", color="#0F1B2D")),
    ),
)
pio.templates.default = "superstore"


def show_chart(fig):
    """Render a Plotly figure on the page (transparent background, dark readable text)."""
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_coloraxes(colorbar_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, theme=None)

# ---------------------------------------------------------------
# STYLING  ("Executive": navy, slate greys, muted bronze accents)
#   Navy      : #0F1B2D   Blue   : #1F3A5F   Bronze : #B08D57
#   Profit    : #2F7D5B   Loss   : #B4443F   Muted  : #5F6B7A
#   Page bg   : #F3F4F6   Border : #E2E5EA
# ---------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:wght@500;600;700&display=swap');

    /* ===========================================================
       THEME: "Executive"  (navy, slate greys, muted bronze)
       navy #0F1B2D | blue #1F3A5F | bronze #B08D57 | page #F3F4F6
       profit #2F7D5B | loss #B4443F | muted #5F6B7A
       =========================================================== */
    :root {
        --navy: #0F1B2D;
        --blue: #1F3A5F;
        --bronze: #B08D57;
        --bg: #F3F4F6;
        --paper: #FFFFFF;
        --line: #E2E5EA;
        --line-strong: #CBD2DB;
        --muted: #5F6B7A;
        --text-2: #3B4756;
        --profit: #2F7D5B;
        --profit-soft: #EAF4EF;
        --loss: #B4443F;
        --loss-soft: #FAEDEC;
        --soft: #EEF2F7;
        --shadow: 0 1px 2px rgba(15,27,45,0.05), 0 6px 20px rgba(15,27,45,0.06);
        --shadow-hover: 0 2px 4px rgba(15,27,45,0.06), 0 12px 28px rgba(15,27,45,0.10);
        color-scheme: light;
    }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3, h4, .section-title, .brand b, .brand-mark, .metric-card .value,
    .stat-badge .stat-value, .app-header h1, .result-profit h2, .result-loss h2 {
        font-family: 'Source Serif 4', Georgia, serif;
    }

    .stApp { background: var(--bg) !important; color: var(--navy); }
    [data-testid="stAppViewContainer"], .main { background: transparent !important; }
    [data-testid="stHeader"] { background: transparent !important; }
    .block-container { padding-top: 1.2rem !important; max-width: 1400px; }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* sidebar is replaced by the top navigation bar */
    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] { display: none !important; }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li { color: var(--navy); }

    /* ---------- TOP NAV BAR ---------- */
    .st-key-topnav {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0.6rem 1rem;
        box-shadow: var(--shadow);
        margin-bottom: 1.5rem;
    }
    .brand { display: flex; align-items: center; gap: 0.8rem; }
    .brand-mark {
        width: 42px; height: 42px;
        background: var(--navy);
        border-radius: 9px;
        border-bottom: 3px solid var(--bronze);
        display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 1.3rem; color: #FFFFFF;
    }
    .brand b { display: block; font-size: 1.2rem; line-height: 1.15; color: var(--navy); }
    .brand small { display: block; font-size: 0.72rem; color: var(--muted); font-weight: 500; letter-spacing: 0.02em; }

    .st-key-topnav .stButton>button {
        background: transparent !important;
        color: var(--text-2) !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        border-radius: 8px !important;
        padding: 0.55rem 0.7rem;
        font-size: 0.86rem;
        font-weight: 500;
    }
    .st-key-topnav .stButton>button:hover {
        background: var(--soft) !important;
        color: var(--navy) !important;
        transform: none;
        box-shadow: none !important;
    }
    .st-key-topnav .stButton>button[kind="primary"],
    .st-key-topnav .stButton>button[data-testid="stBaseButton-primary"] {
        background: var(--navy) !important;
        color: #FFFFFF !important;
        font-weight: 600;
        box-shadow: 0 2px 6px rgba(15,27,45,0.25) !important;
    }

    /* ---------- PAGE HEADER ---------- */
    .app-header {
        padding: 1.7rem 2rem;
        background: linear-gradient(120deg, #0F1B2D 0%, #1F3A5F 100%);
        border-radius: 14px;
        margin-bottom: 1.7rem;
        box-shadow: var(--shadow);
        position: relative;
        overflow: hidden;
        border-bottom: 3px solid var(--bronze);
    }
    .app-header::before {
        content: '';
        position: absolute;
        top: -120px; right: -80px;
        width: 340px; height: 340px;
        border-radius: 50%;
        border: 1px solid rgba(255,255,255,0.10);
        box-shadow: 0 0 0 40px rgba(255,255,255,0.025), 0 0 0 80px rgba(255,255,255,0.02);
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 600;
        color: #FFFFFF;
        position: relative;
        letter-spacing: -0.005em;
    }
    .app-header p {
        margin: 0.4rem 0 0 0;
        font-size: 0.97rem;
        color: #C9D3E0;
        position: relative;
    }

    /* ---------- CARDS ---------- */
    .card {
        background: var(--paper);
        padding: 1.3rem 1.5rem;
        border-radius: 12px;
        border: 1px solid var(--line);
        box-shadow: var(--shadow);
        margin-bottom: 1.4rem;
        transition: box-shadow 0.2s ease, transform 0.2s ease;
    }
    .card:hover { box-shadow: var(--shadow-hover); transform: translateY(-2px); }

    /* ---------- INFO CARD ---------- */
    .info-glass {
        background: #F8F5EE;
        border: 1px solid #E8DFC9;
        border-left: 4px solid var(--bronze);
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin: 1.2rem 0;
    }

    /* ---------- STAT BADGE ---------- */
    .stat-badge {
        background: var(--paper);
        padding: 0.9rem 1.2rem;
        border-radius: 10px;
        border: 1px solid var(--line);
        border-left: 4px solid var(--blue);
        box-shadow: var(--shadow);
        margin-bottom: 1rem;
        transition: box-shadow 0.2s ease;
    }
    .stat-badge:hover { box-shadow: var(--shadow-hover); }
    .stat-badge.green  { border-left-color: var(--profit); }
    .stat-badge.red    { border-left-color: var(--loss); }
    .stat-badge.purple { border-left-color: var(--blue); }
    .stat-badge.orange { border-left-color: var(--bronze); }
    .stat-badge .stat-label {
        font-size: 0.72rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
        margin: 0;
    }
    .stat-badge .stat-value {
        font-size: 1.4rem;
        font-weight: 600;
        color: var(--navy);
        margin: 0.15rem 0 0 0;
    }

    /* ---------- METRIC CARDS ---------- */
    .metric-card {
        background: var(--paper);
        padding: 1.05rem 1.25rem 1.1rem 1.25rem;
        border-radius: 12px;
        border: 1px solid var(--line);
        border-top: 3px solid var(--blue);
        box-shadow: var(--shadow);
        text-align: left;
        transition: box-shadow 0.2s ease, transform 0.2s ease;
    }
    .metric-card.t1 { border-top-color: var(--blue); }
    .metric-card.t2 { border-top-color: var(--profit); }
    .metric-card.t3 { border-top-color: var(--loss); }
    .metric-card.t4 { border-top-color: var(--bronze); }
    .metric-card:hover { box-shadow: var(--shadow-hover); transform: translateY(-2px); }
    .metric-card .icon {
        width: 38px; height: 38px;
        display: flex; align-items: center; justify-content: center;
        background: var(--soft);
        border-radius: 9px;
        font-size: 1.15rem;
        margin-bottom: 0.7rem;
    }
    .metric-card .label {
        font-size: 0.72rem;
        color: var(--muted);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .metric-card .value {
        font-size: 1.75rem;
        font-weight: 600;
        color: var(--navy);
        line-height: 1.2;
    }

    /* ---------- RESULT BADGES ---------- */
    .result-profit, .result-loss {
        color: var(--navy);
        padding: 1.8rem 1.6rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: var(--shadow);
        animation: fadeSlideIn 0.4s ease;
        margin-bottom: 0.6rem;
    }
    .result-profit { background: var(--profit-soft); border: 1px solid #BFDCCB; border-top: 4px solid var(--profit); }
    .result-loss   { background: var(--loss-soft);   border: 1px solid #E6C4C1; border-top: 4px solid var(--loss); }
    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .result-profit h2, .result-loss h2 { margin: 0; font-size: 2rem; font-weight: 600; }
    .result-profit h2 { color: #1F6B4B; }
    .result-loss h2   { color: #9A3530; }
    .result-profit p, .result-loss p { margin: 0.3rem 0 0 0; color: var(--text-2); }

    /* ---------- PULSING DOT ---------- */
    .pulse-dot {
        display: inline-block;
        width: 10px; height: 10px;
        border-radius: 50%;
        background: var(--profit);
        margin-right: 8px;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0 rgba(47,125,91,0.5); }
        70%  { box-shadow: 0 0 0 8px rgba(47,125,91,0); }
        100% { box-shadow: 0 0 0 0 rgba(47,125,91,0); }
    }

    /* ---------- CONFIDENCE BAR ---------- */
    .confidence-bar-bg {
        background: rgba(15,27,45,0.10);
        border-radius: 20px;
        height: 8px;
        margin: 0.9rem auto 0 auto;
        max-width: 280px;
        overflow: hidden;
    }
    .confidence-bar-fill { height: 100%; background: var(--navy); border-radius: 20px; transition: width 1s ease; }

    /* ---------- BUTTONS ---------- */
    .stButton>button, .stDownloadButton>button {
        background: var(--blue) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--blue) !important;
        border-radius: 8px !important;
        padding: 0.65rem 1.4rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        box-shadow: 0 1px 2px rgba(15,27,45,0.15);
        transition: background 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
    }
    .stButton>button { width: 100%; }
    .stButton>button p, .stDownloadButton>button p { color: inherit !important; font-weight: 600; }
    .stButton>button:hover, .stDownloadButton>button:hover {
        background: var(--navy) !important;
        border-color: var(--navy) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(15,27,45,0.25);
        transform: translateY(-1px);
    }
    .stButton>button:active, .stDownloadButton>button:active { transform: translateY(0); box-shadow: none; }
    .stDownloadButton>button {
        background: var(--paper) !important;
        color: var(--blue) !important;
        border: 1px solid var(--blue) !important;
    }
    .stDownloadButton>button:hover { background: var(--soft) !important; color: var(--navy) !important; border-color: var(--navy) !important; }

    /* ---------- INPUT WIDGETS ---------- */
    [data-testid="stWidgetLabel"] p {
        color: var(--text-2) !important;
        font-weight: 600;
        font-size: 0.84rem;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"],
    [data-testid="stNumberInputContainer"] {
        background: var(--paper) !important;
        border: 1px solid var(--line-strong) !important;
        border-radius: 8px !important;
    }
    [data-testid="stSelectbox"] div[data-rac][role="group"],
    [data-testid="stMultiSelect"] div[data-rac][role="group"] {
        background: var(--paper) !important;
        border: 1px solid var(--line-strong) !important;
        border-radius: 8px !important;
    }
    [data-testid="stSelectbox"] div[data-rac][role="group"] input,
    [data-testid="stSelectbox"] div[data-rac][role="group"] button { color: var(--navy) !important; background: transparent !important; }
    div[data-baseweb="base-input"] { background: transparent !important; border: none !important; }
    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input,
    div[data-baseweb="base-input"] input {
        color: var(--navy) !important;
        -webkit-text-fill-color: var(--navy) !important;
    }
    div[data-baseweb="select"] svg { fill: var(--muted) !important; }
    [data-testid="stNumberInput"] button {
        background: var(--soft) !important;
        color: var(--navy) !important;
        border: none !important;
    }
    [data-testid="stNumberInput"] button svg { fill: var(--navy) !important; }
    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"]:focus-within {
        border-color: var(--blue) !important;
        box-shadow: 0 0 0 3px rgba(31,58,95,0.15) !important;
    }
    div[data-baseweb="tag"] {
        background: var(--soft) !important;
        border: 1px solid var(--line-strong) !important;
        border-radius: 6px !important;
    }
    div[data-baseweb="tag"] span, div[data-baseweb="tag"] svg { color: var(--navy) !important; fill: var(--navy) !important; }
    ul[role="listbox"], div[data-baseweb="popover"] > div, div[data-baseweb="menu"] {
        background: var(--paper) !important;
        border: 1px solid var(--line-strong) !important;
        border-radius: 8px !important;
    }
    li[role="option"] { background: var(--paper) !important; color: var(--navy) !important; }
    li[role="option"]:hover, li[role="option"][aria-selected="true"] { background: var(--soft) !important; }

    [data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"],
    [data-testid="stSliderTickBarMax"] { color: var(--navy) !important; font-weight: 600; }
    div[data-baseweb="slider"] div[role="slider"] {
        background: var(--blue) !important;
        border: 3px solid #FFFFFF !important;
        box-shadow: 0 1px 4px rgba(15,27,45,0.35) !important;
    }

    /* ---------- TABLES / ALERTS ---------- */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 10px;
        overflow: hidden;
        box-shadow: var(--shadow);
    }
    [data-testid="stAlert"] {
        border: 1px solid #CFE5DA;
        border-left: 4px solid var(--profit);
        border-radius: 10px;
        background: var(--profit-soft) !important;
    }
    [data-testid="stAlert"] * { color: var(--navy) !important; }

    /* ---------- SECTION TITLE ---------- */
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: var(--navy);
        margin: 0.5rem 0 1rem 0;
        padding-left: 0.75rem;
        border-left: 3px solid var(--bronze);
        line-height: 1.25;
    }
    .card .section-title { margin-top: 0; }

    /* ---------- FOOTER ---------- */
    .footer-strip {
        margin-top: 2.2rem;
        padding: 0.8rem 1rem;
        border-top: 1px solid var(--line-strong);
        text-align: center;
        color: var(--muted);
        font-size: 0.82rem;
        letter-spacing: 0.02em;
    }
    /* ---------- FIX: NUMBER INPUT TEXT COLOR ONLY ---------- */
    [data-testid="stNumberInput"] input,
    [data-testid="stNumberInput"] input:focus {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
    }

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------

from pathlib import Path

@st.cache_data
def load_data():
    file_path = Path(__file__).resolve().parent / "superstore_cleaned.csv"
    df = pd.read_csv(file_path)
    return df


df = load_data()
df.columns = df.columns.astype(str).str.strip()

required_columns = [
    "Sales", "Profit", "Profit Status", "Discount", "Order Month Number",
    "Quantity", "Ship Mode", "Segment", "Region", "Category", "Sub-Category"
]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    st.error("Dataset is missing required columns: " + ", ".join(missing_columns))
    st.stop()

# Delivery Days is excluded because it is normally unknown when an order is placed.
# The original form layout is preserved; only the unavailable input is removed.
FEATURES = [
    "Sales", "Quantity", "Discount", "Order Month Number",
    "Ship Mode", "Segment", "Region", "Category", "Sub-Category"
]
CATEGORICAL = ["Ship Mode", "Segment", "Region", "Category", "Sub-Category"]
NUMERIC = ["Sales", "Quantity", "Discount", "Order Month Number"]

# ---------------------------------------------------------------
# MODEL TRAINING (cached so it only runs once per session)
# ---------------------------------------------------------------
@st.cache_resource
def train_models(data: pd.DataFrame):
    """Train models with preprocessing fitted only on the training split."""
    X = data[FEATURES].copy()
    y = data["Profit Status"].astype(str).str.strip()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    def make_pipeline(estimator, scale_numeric=False):
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", Pipeline(steps=numeric_steps), NUMERIC),
                ("categorical", Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]), CATEGORICAL),
            ],
            remainder="drop",
        )
        return Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

    models = {
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=1000), True),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(random_state=42, max_depth=5)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(random_state=42, n_estimators=150, n_jobs=-1)
        ),
    }

    results = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        results[name] = {
            "model": pipeline,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, pos_label="Loss", zero_division=0
            ),
            "recall": recall_score(
                y_test, y_pred, pos_label="Loss", zero_division=0
            ),
            "f1": f1_score(
                y_test, y_pred, pos_label="Loss", zero_division=0
            ),
        }

    comparison = pd.DataFrame([
        {
            "Model": name,
            "Accuracy": result["accuracy"],
            "Loss Precision": result["precision"],
            "Loss Recall": result["recall"],
            "Loss F1-Score": result["f1"],
        }
        for name, result in results.items()
    ]).sort_values(
        by=["Loss F1-Score", "Loss Recall", "Accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    best_name = comparison.iloc[0]["Model"]
    final_model = clone(results[best_name]["model"])
    final_model.fit(X, y)

    return {
        "comparison": comparison,
        "best_name": best_name,
        "final_model": final_model,
    }


model_bundle = train_models(df)


def predict_profit_status(input_dict):
    # The fitted pipeline performs the same encoding and scaling used in training.
    row = pd.DataFrame([input_dict], columns=FEATURES)
    final_model = model_bundle["final_model"]
    pred = final_model.predict(row)[0]

    proba = None
    if hasattr(final_model, "predict_proba"):
        classes = list(final_model.named_steps["model"].classes_)
        probs = final_model.predict_proba(row)[0]
        proba = dict(zip(classes, probs))

    return pred, proba


# ---------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------
# Navigation pages config
NAV_PAGES = [
    {"label": "Profit / Loss Predictor", "icon": "🔮", "key": "Profit/Loss Predictor"},
    {"label": "Data View",              "icon": "📋", "key": "Data View"},
    {"label": "Visualizations",         "icon": "📈", "key": "Visualizations"},
    {"label": "Findings & Conclusion",  "icon": "📝", "key": "Findings & Conclusion"},
]

if "active_page" not in st.session_state:
    st.session_state.active_page = "Profit/Loss Predictor"

with st.container(key="topnav"):
    nav_cols = st.columns([2.5, 1.55, 1.0, 1.15, 1.6], vertical_alignment="center")
    nav_cols[0].markdown(
        '<div class="brand"><div class="brand-mark">S</div>'
        '<div><b>Superstore</b><small>Analysis &amp; Profit Loss Predictor</small></div></div>',
        unsafe_allow_html=True,
    )
    # Navigation buttons (the active page is highlighted via the primary button style)
    for i, nav in enumerate(NAV_PAGES):
        is_active = st.session_state.active_page == nav["key"]
        btn_clicked = nav_cols[i + 1].button(
            f"{nav['icon']}  {nav['label']}",
            key=f"nav_{i}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        )
        if btn_clicked:
            st.session_state.active_page = nav["key"]
            st.rerun()

page = st.session_state.active_page

# =================================================================
# PAGE 1 — PROFIT/LOSS PREDICTOR (HOME)
# =================================================================
if page == "Profit/Loss Predictor":
    st.markdown("""
    <div class="app-header">
        <h1>📊 Superstore Profit / Loss Predictor</h1>
        <p>Enter order details below to predict whether the order will result in a Profit or a Loss.</p>
    </div>
    """, unsafe_allow_html=True)

    # --- Quick Stats Row ---
    loss_count = int((df["Profit Status"] == "Loss").sum())
    profit_count = int((df["Profit Status"] == "Profit").sum())
    avg_discount = df["Discount"].mean()
    avg_profit = df["Profit"].mean()

    qs1, qs2, qs3, qs4 = st.columns(4)
    for col_qs, icon_qs, label_qs, value_qs, tint_qs in zip(
        [qs1, qs2, qs3, qs4],
        ["📦", "✅", "⚠️", "💰"],
        ["Total Orders", "Profitable", "Loss-Making", "Avg Profit"],
        [f"{len(df):,}", f"{profit_count:,}", f"{loss_count:,}", f"${avg_profit:,.2f}"],
        ["t1", "t2", "t3", "t4"],
    ):
        col_qs.markdown(f"""<div class="metric-card {tint_qs}">
            <div class="icon">{icon_qs}</div>
            <div class="label">{label_qs}</div>
            <div class="value">{value_qs}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.markdown('<div class="section-title">🛒 Order Details</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            sales = st.number_input("Sales ($)", min_value=0.0, value=100.0, step=10.0)
            quantity = st.number_input("Quantity", min_value=1, max_value=20, value=2, step=1)
            discount = st.slider("Discount", min_value=0.0, max_value=0.8, value=0.0, step=0.05)
        with c2:
            month = st.selectbox("Order Month", list(range(1, 13)), index=10,
                                  format_func=lambda m: pd.Timestamp(2020, m, 1).strftime("%B"))

        c3, c4 = st.columns(2)
        with c3:
            ship_mode = st.selectbox("Ship Mode", sorted(df["Ship Mode"].unique()))
            segment = st.selectbox("Segment", sorted(df["Segment"].unique()))
        with c4:
            region = st.selectbox("Region", sorted(df["Region"].unique()))
            category = st.selectbox("Category", sorted(df["Category"].unique()))

        sub_options = sorted(df[df["Category"] == category]["Sub-Category"].unique())
        sub_category = st.selectbox("Sub-Category", sub_options)

        predict_btn = st.button("🔮 Predict Profit / Loss")


        # --- Discount Risk Indicator (always visible) ---
        if discount >= 0.3:
            risk_color, risk_label, risk_icon = "#B4443F", "High Risk", "🔴"
        elif discount >= 0.15:
            risk_color, risk_label, risk_icon = "#B7791F", "Moderate Risk", "🟡"
        else:
            risk_color, risk_label, risk_icon = "#2F7D5B", "Low Risk", "🟢"

        high_disc_loss = df[df["Discount"] >= 0.3]
        high_disc_rate = (high_disc_loss["Profit Status"] == "Loss").mean() * 100 if len(high_disc_loss) else 0

        st.markdown(f"""
        <div class="info-glass">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:0.5rem;">
                <span style="font-size:1.3rem;">{risk_icon}</span>
                <span style="font-weight:600; color:#0F1B2D; font-size:1rem;">Discount Risk: <span style="color:{risk_color}">{risk_label}</span></span>
            </div>
            <p style="margin:0; color:#4A5565; font-size:0.85rem;">
                Your discount is set to <b>{discount*100:.0f}%</b>. In the dataset, orders with ≥30% discount have a
                <b style="color:#B4443F">{high_disc_rate:.1f}%</b> loss rate.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        if predict_btn:
            input_dict = {
                "Sales": sales, "Quantity": quantity, "Discount": discount,
                "Order Month Number": month,
                "Ship Mode": ship_mode, "Segment": segment, "Region": region,
                "Category": category, "Sub-Category": sub_category,
            }
            pred, proba = predict_profit_status(input_dict)

            css_class = "result-profit" if pred == "Profit" else "result-loss"
            icon = "✅" if pred == "Profit" else "⚠️"
            confidence = proba[pred] * 100 if proba else None

            conf_bar_html = ""
            if confidence:
                conf_bar_html = f'<div class="confidence-bar-bg"><div class="confidence-bar-fill" style="width:{confidence:.0f}%"></div></div>'

            st.markdown(f"""
            <div class="{css_class}">
                <h2>{icon} Predicted: {pred}</h2>
                <p>{'This order is expected to be profitable.' if pred=='Profit' else 'This order is expected to result in a loss.'}</p>
                {f'<p style="font-size:1.5rem;font-weight:700;margin-top:0.6rem;position:relative;">{confidence:.1f}% estimated probability</p>' if confidence else ''}
                {conf_bar_html}
            </div>
            """, unsafe_allow_html=True)

            if proba:
                st.markdown("<br>", unsafe_allow_html=True)

                # Confidence gauge donut
                profit_prob = proba.get("Profit", 0)
                loss_prob = proba.get("Loss", 0)
                fig_gauge = go.Figure(go.Pie(
                    values=[profit_prob, loss_prob],
                    labels=["Profit", "Loss"],
                    hole=0.7,
                    marker=dict(colors=["#2F7D5B", "#B4443F"], line=dict(color="#FFFFFF", width=2)),
                    textinfo="label+percent",
                    textfont=dict(size=13, color="#0F1B2D"),
                    insidetextfont=dict(color="#FFFFFF"),
                    outsidetextfont=dict(color="#0F1B2D"),
                    hoverinfo="label+percent",
                ))
                fig_gauge.update_layout(
                    height=250, margin=dict(l=10, r=10, t=30, b=30),
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    annotations=[dict(text=f"<b>{confidence:.0f}%</b>" if confidence else "",
                                       x=0.5, y=0.5, font_size=22, showarrow=False,
                                       font_color="#0F1B2D")]
                )
                show_chart(fig_gauge)

                # Probability bar
                fig = go.Figure(go.Bar(
                    x=list(proba.values()), y=list(proba.keys()), orientation="h",
                    marker_color=["#2F7D5B" if k == "Profit" else "#B4443F" for k in proba.keys()],
                    text=[f"{v*100:.1f}%" for v in proba.values()], textposition="outside",
                    marker=dict(line=dict(width=0), cornerradius=6),
                ))
                fig.update_layout(
                    height=150, margin=dict(l=10, r=70, t=10, b=10),
                    xaxis=dict(range=[0, 1.2], title="Probability", showgrid=False),
                    yaxis=dict(showgrid=False),
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                show_chart(fig)

            # Input summary badges
            st.markdown(f"""
            <div class="stat-badge green">
                <p class="stat-label">Order Summary</p>
                <p class="stat-value">${sales:,.2f} × {quantity} items</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="stat-badge {'red' if discount >= 0.3 else 'orange' if discount >= 0.15 else 'purple'}">
                <p class="stat-label">Discount Applied</p>
                <p class="stat-value">{discount*100:.0f}%</p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="card" style="text-align:center; padding:3rem 1.5rem;">
                <div style="font-size:3rem; margin-bottom:0.5rem;">🔮</div>
                <h3 style="color:#1F3A5F; margin:0;">Ready to Predict</h3>
                <p style="color:#5F6B7A; margin:0.5rem 0 0 0;">Fill in the order details on the left and click <b>Predict</b> to see the result</p>
            </div>
            """, unsafe_allow_html=True)

            # Quick insights while waiting
            cat_profit = df.groupby("Category")["Profit"].sum().sort_values(ascending=True)
            fig_cat = px.bar(
                x=cat_profit.values, y=cat_profit.index, orientation="h",
                color=cat_profit.values,
                color_continuous_scale=["#B4443F", "#E3DCCB", "#2F7D5B"],
                labels={"x": "Total Profit ($)", "y": ""},
            )
            fig_cat.update_layout(
                height=200, margin=dict(l=10, r=10, t=30, b=10),
                title=dict(text="Profit by Category", font=dict(size=14, color="#0F1B2D")),
                showlegend=False, coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            show_chart(fig_cat)

        # Model in Use section with pulse dot
        best_acc = model_bundle["comparison"].iloc[0]["Accuracy"]
        st.markdown(f"""
        <div class="card">
            <div class="section-title"><span class="pulse-dot"></span> Model in Use</div>
            <p style="color:#4A5565; margin:0;">Best-performing model selected automatically: <b style="color:#1F3A5F">{model_bundle['best_name']}</b></p>
            <p style="color:#5F6B7A; font-size:0.85rem; margin:0.3rem 0 0 0;">Ranked by Loss F1-Score → Loss Recall → Accuracy &nbsp;|&nbsp; Accuracy: <b>{best_acc*100:.1f}%</b></p>
        </div>
        """, unsafe_allow_html=True)

    # --- Bottom row: Dataset quick insights ---
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">📈 Quick Dataset Insights</div>', unsafe_allow_html=True)

    ins1, ins2, ins3 = st.columns(3)

    with ins1:
        region_profit = df.groupby("Region")["Profit"].sum().reset_index().sort_values("Profit")
        fig_r = px.bar(region_profit, x="Profit", y="Region", orientation="h",
                       color="Profit", color_continuous_scale=["#B4443F", "#E3DCCB", "#2F7D5B"])
        fig_r.update_layout(height=250, margin=dict(l=10, r=10, t=35, b=10),
                            title=dict(text="Profit by Region", font=dict(size=13, color="#0F1B2D")),
                            coloraxis_showscale=False,
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_r)

    with ins2:
        seg_data = df.groupby("Segment")["Profit Status"].value_counts().unstack(fill_value=0)
        fig_s = go.Figure()
        if "Profit" in seg_data.columns:
            fig_s.add_trace(go.Bar(name="Profit", x=seg_data.index, y=seg_data["Profit"],
                                    marker_color="#2F7D5B"))
        if "Loss" in seg_data.columns:
            fig_s.add_trace(go.Bar(name="Loss", x=seg_data.index, y=seg_data["Loss"],
                                    marker_color="#B4443F"))
        fig_s.update_layout(barmode="group", height=250, margin=dict(l=10, r=10, t=35, b=10),
                            title=dict(text="Profit vs Loss by Segment", font=dict(size=13, color="#0F1B2D")),
                            legend=dict(orientation="h", y=1.15),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_s)

    with ins3:
        ship_loss = df.groupby("Ship Mode")["Profit Status"].apply(
            lambda s: (s == "Loss").mean() * 100
        ).reset_index(name="Loss Rate (%)")
        fig_sh = px.bar(ship_loss, x="Ship Mode", y="Loss Rate (%)",
                        color="Loss Rate (%)", color_continuous_scale=["#2F7D5B", "#E3DCCB", "#B4443F"])
        fig_sh.update_layout(height=250, margin=dict(l=10, r=10, t=35, b=10),
                             title=dict(text="Loss Rate by Ship Mode", font=dict(size=13, color="#0F1B2D")),
                             coloraxis_showscale=False,
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_sh)

# =================================================================
# PAGE 2 — DATA VIEW
# =================================================================
elif page == "Data View":
    st.markdown("""
    <div class="app-header">
        <h1>🗂️ Dataset Explorer</h1>
        <p>Browse, filter, and download the cleaned Superstore dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    for col, icon_m, label, value, tint_m in zip(
        [m1, m2, m3, m4],
        ["📦", "💵", "📈", "📉"],
        ["Total Orders", "Total Sales", "Total Profit", "Loss Orders"],
        [f"{len(df):,}", f"${df['Sales'].sum():,.0f}", f"${df['Profit'].sum():,.0f}",
         f"{(df['Profit Status']=='Loss').sum():,} ({(df['Profit Status']=='Loss').mean()*100:.1f}%)"],
        ["t1", "t2", "t3", "t4"],
    ):
        col.markdown(f"""<div class="metric-card {tint_m}">
            <div class="icon">{icon_m}</div>
            <div class="label">{label}</div>
            <div class="value">{value}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔍 Filters</div>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        region_f = st.multiselect("Region", sorted(df["Region"].unique()))
    with f2:
        category_f = st.multiselect("Category", sorted(df["Category"].unique()))
    with f3:
        segment_f = st.multiselect("Segment", sorted(df["Segment"].unique()))
    with f4:
        status_f = st.multiselect("Profit Status", sorted(df["Profit Status"].unique()))

    filtered = df.copy()
    if region_f:
        filtered = filtered[filtered["Region"].isin(region_f)]
    if category_f:
        filtered = filtered[filtered["Category"].isin(category_f)]
    if segment_f:
        filtered = filtered[filtered["Segment"].isin(segment_f)]
    if status_f:
        filtered = filtered[filtered["Profit Status"].isin(status_f)]



    st.markdown(f'<div class="section-title">📋 Showing {len(filtered):,} of {len(df):,} records</div>',
                unsafe_allow_html=True)
    st.dataframe(filtered, use_container_width=True, height=430)

    st.download_button(
        "⬇️ Download Filtered Data (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="superstore_filtered.csv",
        mime="text/csv",
    )

    # --- Filtered data visual summaries ---
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Filtered Data Overview</div>', unsafe_allow_html=True)

    dv1, dv2 = st.columns(2)
    with dv1:

        filt_status = filtered["Profit Status"].value_counts().reset_index()
        filt_status.columns = ["Profit Status", "Count"]
        fig_dv1 = px.pie(filt_status, names="Profit Status", values="Count", hole=0.55,
                         color="Profit Status", color_discrete_map={"Profit": "#2F7D5B", "Loss": "#B4443F"})
        fig_dv1.update_traces(marker=dict(line=dict(color="#FFFFFF", width=2)))
        fig_dv1.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                              title=dict(text="Profit vs Loss Split", font=dict(size=13, color="#0F1B2D")),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_dv1)


    with dv2:

        fig_dv2 = px.histogram(filtered, x="Sales", nbins=40, color_discrete_sequence=["#1F3A5F"],
                               opacity=0.85)
        fig_dv2.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                              title=dict(text="Sales Distribution", font=dict(size=13, color="#0F1B2D")),
                              xaxis_title="Sales ($)", yaxis_title="Count",
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_dv2)


# =================================================================
# PAGE 3 — VISUALIZATIONS
# =================================================================
elif page == "Visualizations":
    st.markdown("""
    <div class="app-header">
        <h1>📈 Visual Insights</h1>
        <p>Explore sales, profit, and discount patterns across the business.</p>
    </div>
    """, unsafe_allow_html=True)

    row1c1, row1c2 = st.columns(2)
    with row1c1:
        st.markdown('<div class="section-title">Profit Status Distribution</div>', unsafe_allow_html=True)
        pie_data = df["Profit Status"].value_counts().reset_index()
        pie_data.columns = ["Profit Status", "Count"]
        fig = px.pie(pie_data, names="Profit Status", values="Count", hole=0.5,
                     color="Profit Status", color_discrete_map={"Profit": "#2F7D5B", "Loss": "#B4443F"})
        fig.update_traces(marker=dict(line=dict(color="#FFFFFF", width=2)))
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=320)
        show_chart(fig)


    with row1c2:
        st.markdown('<div class="section-title">Sales vs Profit by Category</div>', unsafe_allow_html=True)
        cat_agg = df.groupby("Category")[["Sales", "Profit"]].sum().reset_index()
        fig = px.bar(cat_agg, x="Category", y=["Sales", "Profit"], barmode="group",
                     color_discrete_sequence=["#1F3A5F", "#B08D57"])
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=320,
                           legend=dict(orientation="h", y=1.15))
        show_chart(fig)


    row2c1, row2c2 = st.columns(2)
    with row2c1:
        st.markdown('<div class="section-title">Profit by Region</div>', unsafe_allow_html=True)
        reg_agg = df.groupby("Region")["Profit"].sum().reset_index().sort_values("Profit")
        fig = px.bar(reg_agg, x="Profit", y="Region", orientation="h",
                     color="Profit", color_continuous_scale=["#B4443F", "#E3DCCB", "#2F7D5B"])
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=320)
        show_chart(fig)


    with row2c2:
        st.markdown('<div class="section-title">Discount vs Profit</div>', unsafe_allow_html=True)
        sample = df.sample(min(1500, len(df)), random_state=1)
        fig = px.scatter(sample, x="Discount", y="Profit", color="Profit Status",
                          color_discrete_map={"Profit": "#2F7D5B", "Loss": "#B4443F"}, opacity=0.6)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=320)
        show_chart(fig)


    st.markdown('<div class="section-title">Monthly Sales & Profit Trend</div>', unsafe_allow_html=True)
    month_agg = df.groupby(["Order Year", "Order Month Number"])[["Sales", "Profit"]].sum().reset_index()
    month_agg["Period"] = month_agg["Order Year"].astype(str) + "-" + month_agg["Order Month Number"].astype(str).str.zfill(2)
    month_agg = month_agg.sort_values(["Order Year", "Order Month Number"])
    fig = px.line(month_agg, x="Period", y=["Sales", "Profit"],
                  color_discrete_sequence=["#1F3A5F", "#B08D57"])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=340,
                       legend=dict(orientation="h", y=1.15), xaxis_tickangle=-45)
    show_chart(fig)


    st.markdown('<div class="section-title">Loss Rate by Sub-Category</div>', unsafe_allow_html=True)
    loss_rate = df.groupby("Sub-Category")["Profit Status"].apply(
        lambda s: (s == "Loss").mean() * 100
    ).reset_index(name="Loss Rate (%)").sort_values("Loss Rate (%)", ascending=False)
    fig = px.bar(loss_rate, x="Sub-Category", y="Loss Rate (%)",
                 color="Loss Rate (%)", color_continuous_scale=["#2F7D5B", "#E3DCCB", "#B4443F"])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=340, xaxis_tickangle=-30,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    show_chart(fig)



    # --- Top vs Bottom Sub-Categories by Profit ---
    row3c1, row3c2 = st.columns(2)
    with row3c1:
        st.markdown('<div class="section-title">🏆 Top 5 Most Profitable Sub-Categories</div>', unsafe_allow_html=True)
        sub_profit = df.groupby("Sub-Category")["Profit"].sum().sort_values(ascending=False)
        top5 = sub_profit.head(5).reset_index()
        top5.columns = ["Sub-Category", "Profit"]
        fig_top = px.bar(top5, x="Profit", y="Sub-Category", orientation="h",
                         color_discrete_sequence=["#2F7D5B"])
        fig_top.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
                              yaxis=dict(autorange="reversed"),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_top)


    with row3c2:
        st.markdown('<div class="section-title">📉 Top 5 Least Profitable Sub-Categories</div>', unsafe_allow_html=True)
        bot5 = sub_profit.tail(5).reset_index()
        bot5.columns = ["Sub-Category", "Profit"]
        fig_bot = px.bar(bot5, x="Profit", y="Sub-Category", orientation="h",
                         color_discrete_sequence=["#B4443F"])
        fig_bot.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_bot)


# =================================================================
# PAGE 4 — FINDINGS & CONCLUSION
# =================================================================
elif page == "Findings & Conclusion":
    st.markdown("""
    <div class="app-header">
        <h1>📝 Findings & Conclusion</h1>
        <p>Model performance comparison and key business takeaways.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">🤖 Model Comparison</div>', unsafe_allow_html=True)
    comp_display = model_bundle["comparison"].copy()
    for c in ["Accuracy", "Loss Precision", "Loss Recall", "Loss F1-Score"]:
        comp_display[c] = (comp_display[c] * 100).round(2).astype(str) + "%"
    st.dataframe(comp_display, use_container_width=True, hide_index=True)
    st.success(f"🏆 Best model selected: **{model_bundle['best_name']}** "
               f"(ranked by Loss F1-Score → Loss Recall → Accuracy)")


    # --- Visual model comparison chart ---
    st.markdown('<div class="section-title">📊 Model Performance Comparison</div>', unsafe_allow_html=True)
    comp_raw = model_bundle["comparison"].copy()
    fig_models = go.Figure()
    colors = ["#1F3A5F", "#2F7D5B", "#B08D57", "#5B7C99"]
    for i, metric in enumerate(["Accuracy", "Loss Precision", "Loss Recall", "Loss F1-Score"]):
        fig_models.add_trace(go.Bar(
            name=metric, x=comp_raw["Model"], y=comp_raw[metric] * 100,
            marker_color=colors[i],
            text=[f"{v:.1f}%" for v in comp_raw[metric] * 100],
            textposition="outside",
        ))
    fig_models.update_layout(
        barmode="group", height=340,
        margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(title="Score (%)", range=[0, 105]),
        legend=dict(orientation="h", y=1.15),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    show_chart(fig_models)


    # ---- computed insights ----
    loss_rate_overall = (df["Profit Status"] == "Loss").mean() * 100
    sub_loss = df.groupby("Sub-Category")["Profit Status"].apply(lambda s: (s == "Loss").mean() * 100)
    worst_sub = sub_loss.idxmax()
    worst_sub_rate = sub_loss.max()
    best_region = df.groupby("Region")["Profit"].sum().idxmax()
    worst_region = df.groupby("Region")["Profit"].sum().idxmin()
    high_disc = df[df["Discount"] >= 0.3]
    high_disc_loss_rate = (high_disc["Profit Status"] == "Loss").mean() * 100 if len(high_disc) else 0
    low_disc = df[df["Discount"] < 0.3]
    low_disc_loss_rate = (low_disc["Profit Status"] == "Loss").mean() * 100 if len(low_disc) else 0
    best_category = df.groupby("Category")["Profit"].sum().idxmax()

    # --- Key Findings with stat badges ---
    st.markdown('<div class="section-title">🔍 Key Findings</div>', unsafe_allow_html=True)

    kf1, kf2, kf3, kf4 = st.columns(4)
    kf1.markdown(f"""<div class="stat-badge red">
        <p class="stat-label">Overall Loss Rate</p>
        <p class="stat-value">{loss_rate_overall:.1f}%</p>
    </div>""", unsafe_allow_html=True)
    kf2.markdown(f"""<div class="stat-badge orange">
        <p class="stat-label">Worst Sub-Category</p>
        <p class="stat-value">{worst_sub}</p>
    </div>""", unsafe_allow_html=True)
    kf3.markdown(f"""<div class="stat-badge green">
        <p class="stat-label">Best Region</p>
        <p class="stat-value">{best_region}</p>
    </div>""", unsafe_allow_html=True)
    kf4.markdown(f"""<div class="stat-badge purple">
        <p class="stat-label">Top Category</p>
        <p class="stat-value">{best_category}</p>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    - Overall, **{loss_rate_overall:.1f}%** of all orders in the dataset result in a loss.
    - **{worst_sub}** has the highest loss rate among sub-categories, at **{worst_sub_rate:.1f}%** of its orders.
    - The **{best_region}** region generates the highest total profit, while the **{worst_region}** region generates the lowest.
    - Orders with a discount of **30% or higher** have a loss rate of **{high_disc_loss_rate:.1f}%**, compared to **{low_disc_loss_rate:.1f}%** for orders with lower discounts — deep discounting is strongly linked to losses.
    - The **{best_category}** category contributes the most to overall profit.
    """)


    # --- Discount Impact Visual ---
    disc1, disc2 = st.columns(2)
    with disc1:
        st.markdown('<div class="section-title">⚡ Discount Impact on Loss Rate</div>', unsafe_allow_html=True)
        disc_compare = pd.DataFrame({
            "Discount Level": ["< 30%", "≥ 30%"],
            "Loss Rate (%)": [low_disc_loss_rate, high_disc_loss_rate]
        })
        fig_disc = px.bar(disc_compare, x="Discount Level", y="Loss Rate (%)",
                          color="Discount Level",
                          color_discrete_map={"< 30%": "#2F7D5B", "≥ 30%": "#B4443F"},
                          text="Loss Rate (%)")
        fig_disc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_disc.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10),
                               showlegend=False,
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_disc)


    with disc2:
        st.markdown('<div class="section-title">🌍 Regional Profit Comparison</div>', unsafe_allow_html=True)
        reg_profit = df.groupby("Region")["Profit"].sum().reset_index().sort_values("Profit", ascending=False)
        fig_reg = px.bar(reg_profit, x="Region", y="Profit",
                         color="Profit", color_continuous_scale=["#B4443F", "#E3DCCB", "#2F7D5B"],
                         text="Profit")
        fig_reg.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
        fig_reg.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10),
                              coloraxis_showscale=False,
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        show_chart(fig_reg)


    st.markdown('<div class="section-title">📌 Conclusion</div>', unsafe_allow_html=True)
    st.markdown(f"""
    The analysis shows that **discount level** is one of the strongest drivers of order-level losses —
    orders discounted at 30% or more are considerably more likely to lose money than lightly discounted orders.
    Region and sub-category also matter: certain sub-categories and regions consistently underperform on profit.

    Among the three models tested, **{model_bundle['best_name']}** was selected as the production model because it
    gives the best balance of correctly catching loss-making orders (recall) while keeping overall accuracy high.
    This lets the business flag likely loss-making orders (e.g. before approving a large discount) and intervene early.
    """)

# ---------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------
st.markdown(
    f'<div class="footer-strip">Dataset: {df.shape[0]:,} orders · {df.shape[1]} columns</div>',
    unsafe_allow_html=True,
)
