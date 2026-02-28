"""
AutoHeal Data Pipeline — Enterprise Dashboard
===============================================
Visual-first, minimal-text Streamlit interface.
"""

from __future__ import annotations

import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sys, os

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import Config
from core.quality_engine import QualityEngine
from core.healing_engine import HealingEngine, HealingReport
from core.policy_engine import PolicyEngine
from core.learning_engine import LearningEngine
from storage.database import ProductionDatabase

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoHeal Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for enterprise look ───────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Base */
    html, body, .stMarkdown, .stText, p, span, h1, h2, h3, h4, h5, h6, li, td, th, label, .stButton > button {
        font-family: 'Inter', sans-serif;
    }
    .block-container {padding-top: 1.2rem; padding-bottom: 1rem;}

    /* ── Animated gradient header ── */
    .dashboard-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 40%, #1e293b 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(99, 102, 241, 0.3);
        position: relative;
        overflow: hidden;
        box-shadow: 0 0 40px rgba(99, 102, 241, 0.1);
    }
    .dashboard-header::before {
        content: '';
        position: absolute; top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: conic-gradient(from 0deg, transparent, rgba(99,102,241,0.05), transparent 30%);
        animation: headerRotate 12s linear infinite;
    }
    @keyframes headerRotate { to { transform: rotate(360deg); } }
    .dashboard-header h1 {
        color: #f8fafc; margin: 0; font-size: 1.9rem; font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #3b82f6, #06b6d4);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        position: relative; z-index: 1;
    }
    .dashboard-header p {color: #94a3b8; margin: 0.3rem 0 0 0; font-size: 0.9rem; position: relative; z-index: 1;}

    /* ── Glassmorphism KPI cards ── */
    .kpi-card {
        background: linear-gradient(145deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
        backdrop-filter: blur(12px);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 16px;
        padding: 1.4rem 1.2rem;
        text-align: center;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    .kpi-card::after {
        content: '';
        position: absolute; top: 0; left: -100%;
        width: 100%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(99,102,241,0.08), transparent);
        animation: kpiShimmer 3s ease-in-out infinite;
    }
    @keyframes kpiShimmer { 50% { left: 100%; } }
    .kpi-card:hover {
        border-color: rgba(99, 102, 241, 0.5);
        box-shadow: 0 0 30px rgba(99, 102, 241, 0.15), 0 8px 32px rgba(0,0,0,0.3);
        transform: translateY(-3px);
    }
    .kpi-label {
        color: #94a3b8; font-size: 0.7rem; text-transform: uppercase;
        letter-spacing: 0.1em; font-weight: 600;
    }
    .kpi-value {
        color: #f1f5f9; font-size: 2.2rem; font-weight: 800;
        margin: 0.3rem 0;
        text-shadow: 0 0 20px rgba(99, 102, 241, 0.3);
    }
    .kpi-delta {font-size: 0.85rem; font-weight: 700;}
    .kpi-delta-up {color: #34d399; text-shadow: 0 0 8px rgba(52, 211, 153, 0.4);}
    .kpi-delta-down {color: #f87171; text-shadow: 0 0 8px rgba(248, 113, 113, 0.4);}

    /* ── Badges ── */
    .badge {
        display: inline-block; padding: 0.35rem 1rem; border-radius: 999px;
        font-size: 0.8rem; font-weight: 700; letter-spacing: 0.04em;
        animation: badgePulse 2s ease-in-out infinite;
    }
    @keyframes badgePulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(52,211,153,0.3); }
        50% { box-shadow: 0 0 12px 4px rgba(52,211,153,0.15); }
    }
    .badge-green {background: linear-gradient(135deg, #065f46, #047857); color: #6ee7b7;}
    .badge-yellow {background: linear-gradient(135deg, #713f12, #92400e); color: #fde68a;}
    .badge-red {background: linear-gradient(135deg, #7f1d1d, #991b1b); color: #fca5a5;}
    .badge-blue {background: linear-gradient(135deg, #1e3a5f, #1e40af); color: #93c5fd;}

    /* ── Section titles with shimmer ── */
    .section-title {
        color: #e2e8f0; font-size: 1.15rem; font-weight: 700;
        border-bottom: 2px solid transparent;
        border-image: linear-gradient(90deg, #6366f1, #3b82f6, #06b6d4, transparent) 1;
        padding-bottom: 0.6rem;
        margin: 1.8rem 0 1.2rem 0;
        position: relative;
    }

    /* ── Timeline with gradient dots ── */
    .timeline-item {
        border-left: 3px solid #6366f1;
        padding: 0.75rem 0 0.75rem 1.2rem;
        margin-left: 0.5rem; margin-bottom: 0.5rem;
        position: relative;
        transition: background 0.3s;
    }
    .timeline-item::before {
        content: '';
        position: absolute; left: -7px; top: 0.85rem;
        width: 11px; height: 11px; border-radius: 50%;
        background: linear-gradient(135deg, #818cf8, #6366f1);
        box-shadow: 0 0 8px rgba(99, 102, 241, 0.5);
    }
    .timeline-item-done {border-left-color: #22c55e;}
    .timeline-item-done::before {
        background: linear-gradient(135deg, #4ade80, #22c55e);
        box-shadow: 0 0 8px rgba(34, 197, 94, 0.5);
    }
    .timeline-iter {color: #818cf8; font-size: 0.75rem; text-transform: uppercase; font-weight: 700; letter-spacing: 0.05em;}
    .timeline-detail {color: #e2e8f0; font-size: 0.9rem; line-height: 1.5;}

    /* ── Status cards (Settings) ── */
    .status-card {
        background: linear-gradient(145deg, rgba(30,41,59,0.9), rgba(15,23,42,0.8));
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 12px; padding: 1rem 1.2rem;
        text-align: center; transition: all 0.3s;
    }
    .status-card:hover { border-color: rgba(99,102,241,0.4); }
    .status-dot {
        display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        margin-right: 6px; animation: dotPulse 2s infinite;
    }
    .status-dot-green { background: #34d399; box-shadow: 0 0 6px #34d399; }
    .status-dot-blue { background: #60a5fa; box-shadow: 0 0 6px #60a5fa; }
    @keyframes dotPulse {
        0%, 100% { opacity: 1; } 50% { opacity: 0.5; }
    }

    /* ── Data tables ── */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* ── Buttons ── */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1, #3b82f6) !important;
        border: none !important; font-weight: 700 !important;
        box-shadow: 0 4px 14px rgba(99,102,241,0.3) !important;
        transition: all 0.3s !important;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important;
        transform: translateY(-2px) !important;
    }

    /* ── Download buttons ── */
    .stDownloadButton > button {
        background: linear-gradient(145deg, #1e293b, #0f172a) !important;
        border: 1px solid rgba(99,102,241,0.3) !important;
        transition: all 0.3s !important;
    }
    .stDownloadButton > button:hover {
        border-color: rgba(99,102,241,0.6) !important;
        box-shadow: 0 0 15px rgba(99,102,241,0.2) !important;
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30,41,59,0.8), rgba(15,23,42,0.8));
        border: 1px solid rgba(99,102,241,0.15);
        border-radius: 12px; padding: 0.8rem 1rem;
        transition: all 0.3s;
    }
    [data-testid="stMetric"]:hover {
        border-color: rgba(99,102,241,0.35);
        box-shadow: 0 0 20px rgba(99,102,241,0.1);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.7rem !important; text-transform: uppercase;
        letter-spacing: 0.08em !important; font-weight: 600 !important;
    }

    /* ── Progress bar ── */
    .stProgress > div > div {
        background: linear-gradient(90deg, #6366f1, #3b82f6, #06b6d4) !important;
    }

</style>
""", unsafe_allow_html=True)

# ── Light theme overlay ──────────────────────────────────────────────────
if st.session_state.get("theme") == "light":
    st.markdown("""
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8ecf7 100%) !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8faff 0%, #eef2ff 100%) !important;
    }
    html, body, .stMarkdown, .stText, p, span, h1, h2, h3, h4, h5, h6, li, td, th, label, .stButton > button {
        font-family: 'Inter', -apple-system, sans-serif !important;
        color: #1e293b !important;
    }
    .dashboard-header { background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 60%, #1e293b 100%); }
    .dashboard-header h1 {
        background: linear-gradient(135deg, #818cf8, #3b82f6, #06b6d4);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .dashboard-header p { color: #94a3b8 !important; }
    .kpi-card {
        background: linear-gradient(145deg, rgba(255,255,255,0.9), rgba(241,245,249,0.95)) !important;
        border: 1px solid rgba(99,102,241,0.2) !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08) !important;
    }
    .kpi-label { color: #64748b !important; }
    .kpi-value { color: #1e293b !important; text-shadow: none !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(255,255,255,0.9), rgba(241,245,249,0.95)) !important;
        border: 1px solid rgba(99,102,241,0.15) !important;
    }
    [data-testid="stMetricValue"] { color: #1e293b !important; }
    [data-testid="stMetricLabel"] { color: #64748b !important; }
    .section-title { color: #3b82f6 !important; border-image: linear-gradient(90deg, #6366f1, #3b82f6, #06b6d4, transparent) 1; }
    .status-card {
        background: rgba(255,255,255,0.8) !important;
        border: 1px solid rgba(99,102,241,0.2) !important;
    }
    .timeline-item { border-left: 3px solid #6366f1; }
    </style>
    """, unsafe_allow_html=True)

# ── Helpers ──────────────────────────────────────────────────────────────

def load_uploaded_file(uploaded_file) -> tuple:
    """Load file into DataFrame. Returns (df, error)."""
    try:
        ext = uploaded_file.name.lower().rsplit(".", 1)[-1]
        if ext == "csv":
            try:
                df = pd.read_csv(uploaded_file, encoding="utf-8")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="latin-1")
        elif ext in ("xlsx", "xlsm"):
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        elif ext == "xls":
            df = pd.read_excel(uploaded_file, engine="xlrd")
        elif ext == "json":
            df = pd.read_json(uploaded_file)
        else:
            raise ValueError(f"Unsupported: {ext}")
        if df.empty or len(df.columns) == 0:
            raise ValueError("Empty file.")
        return df, None
    except Exception as exc:
        return None, str(exc)


def convergence_badge(status: str) -> str:
    """Return HTML badge for convergence status."""
    s = status.replace("_", " ").title()
    if "fully" in status.lower():
        return f'<span class="badge badge-green">{s}</span>'
    elif "converged" in status.lower():
        return f'<span class="badge badge-yellow">{s}</span>'
    return f'<span class="badge badge-red">{s}</span>'


def kpi_card(label: str, value: str, delta: str = "", delta_up: bool = True) -> str:
    """Render a styled KPI card as HTML."""
    delta_html = ""
    if delta:
        cls = "kpi-delta-up" if delta_up else "kpi-delta-down"
        delta_html = f'<div class="kpi-delta {cls}">{delta}</div>'
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>"""


# ── Cached resources ─────────────────────────────────────────────────────

def _generate_html_report(report, ds_name: str, healed_df: pd.DataFrame) -> str:
    """Rec #9: Build a standalone HTML healing report."""
    strat_rows = ""
    for a in report.strategy_log:
        strat_rows += (
            f"<tr><td>{a.get('issue_type','')}</td><td>{a.get('column','')}</td>"
            f"<td>{a.get('strategy','')}</td><td>{a.get('quality_delta',0):+.1f}</td>"
            f"<td>{a.get('affected_rows',0)}</td></tr>"
        )
    iter_rows = ""
    for it in report.iterations:
        iter_rows += (
            f"<tr><td>{it.iteration}</td><td>{it.score_before:.1f}</td>"
            f"<td>{it.score_after:.1f}</td><td>{it.issues_before}</td>"
            f"<td>{it.issues_after}</td><td>{len(it.actions_taken)}</td></tr>"
        )
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>AutoHeal Report - {ds_name}</title>
<style>
body{{font-family:system-ui;background:#0f172a;color:#e2e8f0;padding:2rem}}
h1{{color:#3b82f6}} h2{{color:#94a3b8;border-bottom:1px solid #334155;padding-bottom:.5rem}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}
th,td{{padding:.5rem .75rem;text-align:left;border:1px solid #334155}}
th{{background:#1e293b;color:#93c5fd}}
.kpi{{display:inline-block;background:#1e293b;border:1px solid #334155;border-radius:10px;
padding:1rem 2rem;margin:.5rem;text-align:center;min-width:120px}}
.kpi .label{{font-size:.75rem;color:#94a3b8;text-transform:uppercase}}
.kpi .value{{font-size:1.5rem;font-weight:700}}
.green{{color:#34d399}} .badge{{background:#065f46;color:#6ee7b7;padding:.25rem .75rem;
border-radius:999px;font-size:.8rem}}
</style></head><body>
<h1>AutoHeal Report</h1>
<p>Dataset: <strong>{ds_name}</strong> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<h2>Summary</h2>
<div class="kpi"><div class="label">Initial Score</div><div class="value">{report.initial_quality_score:.1f}%</div></div>
<div class="kpi"><div class="label">Final Score</div><div class="value green">{report.final_quality_score:.1f}%</div></div>
<div class="kpi"><div class="label">Issues Fixed</div><div class="value">{report.total_issues_fixed}</div></div>
<div class="kpi"><div class="label">Confidence</div><div class="value">{report.confidence_score:.0%}</div></div>
<div class="kpi"><div class="label">Iterations</div><div class="value">{len(report.iterations)}</div></div>
<p>Convergence: <span class="badge">{report.convergence_status.replace('_',' ').title()}</span></p>
<h2>Iterations</h2>
<table><tr><th>Iter</th><th>Before</th><th>After</th><th>Issues Before</th><th>Issues After</th><th>Actions</th></tr>
{iter_rows}</table>
<h2>Strategy Decisions</h2>
<table><tr><th>Issue Type</th><th>Column</th><th>Strategy</th><th>Delta</th><th>Rows</th></tr>
{strat_rows}</table>
<h2>Data Preview (first 20 rows)</h2>
{healed_df.head(20).to_html(index=False, border=0, classes='preview')}
</body></html>"""


@st.cache_resource
def init_components():
    Config.validate_config()
    return ProductionDatabase(mode=Config.STORAGE_MODE, db_path=Config.SQLITE_DB_PATH), LearningEngine()


def _switch_to_uploaded(uploaded_file, dataset_name_input: str):
    """Callback to switch from sample data back to the uploaded file."""
    df_up, err = load_uploaded_file(uploaded_file)
    if df_up is not None:
        for k in ["healed_df", "healing_report", "quality_engine"]:
            st.session_state.pop(k, None)
        st.session_state.uploaded_data = df_up
        st.session_state._data_source = "upload"
        st.session_state.file_dataset_name = (
            dataset_name_input if dataset_name_input else uploaded_file.name.rsplit(".", 1)[0]
        )


def detect_dataset_type(df: pd.DataFrame) -> str:
    """Rec #7: Infer dataset type from column names."""
    cols_lower = {c.lower() for c in df.columns}

    financial_kw = {"balance", "credit", "debit", "interest", "loan", "account", "ledger"}
    healthcare_kw = {"age", "diagnosis", "patient", "heart_rate", "blood", "bmi", "medication"}
    sales_kw = {"quantity", "price", "unitprice", "order", "orderid", "product", "revenue", "total"}

    f_score = len(cols_lower & financial_kw)
    h_score = len(cols_lower & healthcare_kw)
    s_score = len(cols_lower & sales_kw)

    if f_score >= 2:
        return "financial"
    if h_score >= 2:
        return "healthcare"
    if s_score >= 2:
        return "sales"
    return "general"


db, learning_engine = init_components()

# ── Theme ────────────────────────────────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🩺 AutoHeal")
    st.caption("Self-Healing Data Quality")
    st.divider()

    # Theme toggle
    theme_label = "🌙 Dark" if st.session_state.theme == "dark" else "☀️ Light"
    if st.button(theme_label, key="theme_toggle", use_container_width=True):
        st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
        st.rerun()

    page = st.radio("", ["Dashboard", "Settings"], label_visibility="collapsed")

    st.divider()
    # Rec #7: auto-detect from uploaded data
    auto_type = "general"
    if "uploaded_data" in st.session_state:
        auto_type = detect_dataset_type(st.session_state["uploaded_data"])
    presets = ["sales", "financial", "healthcare", "general"]
    default_idx = presets.index(auto_type) if auto_type in presets else 3
    dataset_type = st.selectbox(
        "Policy Preset", presets, index=default_idx,
        help=f"Auto-detected: **{auto_type}**. Override if needed.",
    )

    st.divider()
    uploaded_file = st.file_uploader(
        "Upload Data", type=["csv", "xlsx", "json"], label_visibility="collapsed",
    )
    dataset_name_input = st.text_input("Dataset Name", placeholder="My_Dataset", label_visibility="collapsed")

    if st.button("Load Sales Sample", use_container_width=True):
        sample = pd.DataFrame({
            "OrderID": range(1, 501),
            "CustomerID": [f"CUST_{i:04d}" for i in range(1, 501)],
            "ProductID": [f"PROD_{i%20:03d}" for i in range(1, 501)],
            "OrderDate": pd.date_range("2025-01-01", periods=500, freq="D"),
            "Quantity": [None if i % 25 == 0 else (0 if i % 15 == 0 else i % 50 + 1) for i in range(500)],
            "UnitPrice": [round(abs(i * 0.99 + 10), 2) if i % 30 != 0 else -round(abs(i * 0.99 + 10), 2) for i in range(500)],
            "Region": [None if i % 20 == 0 else ["North", "South", "East", "West"][i % 4] for i in range(500)],
        })
        sample = pd.concat([sample, sample.head(10)], ignore_index=True)
        for k in ["healed_df", "healing_report", "quality_engine"]:
            st.session_state.pop(k, None)
        st.session_state.uploaded_data = sample
        st.session_state.file_dataset_name = "Sales_Sample"
        st.session_state._data_source = "sample"
        st.rerun()

    if st.button("Clear Session", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    st.divider()
    st.caption("AutoHeal v2.0")

# ── File upload handler ──────────────────────────────────────────────────
if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    is_new_file = st.session_state.get("_last_uploaded_file_id") != file_id

    if is_new_file:
        # Rec #3: validate file size
        max_bytes = Config.MAX_FILE_SIZE_MB * 1024 * 1024
        if uploaded_file.size > max_bytes:
            st.sidebar.error(
                f"File too large ({uploaded_file.size / 1e6:.1f} MB). "
                f"Max allowed: {Config.MAX_FILE_SIZE_MB} MB."
            )
        else:
            df_up, err = load_uploaded_file(uploaded_file)
            if df_up is not None:
                for k in ["healed_df", "healing_report", "quality_engine"]:
                    st.session_state.pop(k, None)
                st.session_state.uploaded_data = df_up
                st.session_state._last_uploaded_file_id = file_id
                st.session_state._data_source = "upload"
                st.session_state._uploaded_file_name = uploaded_file.name
                st.session_state.file_dataset_name = (
                    dataset_name_input if dataset_name_input else uploaded_file.name.rsplit(".", 1)[0]
                )
                st.rerun()
            else:
                st.sidebar.error(f"Could not load file: {err}")
    elif st.session_state.get("_data_source") == "sample":
        # Same file still in uploader but sample is active — offer switch button
        st.sidebar.button(
            f"Switch to {uploaded_file.name}",
            key="switch_to_upload",
            use_container_width=True,
            on_click=lambda: _switch_to_uploaded(uploaded_file, dataset_name_input),
        )

# =========================================================================
# DASHBOARD PAGE
# =========================================================================
if page == "Dashboard":

    # ── Header ───────────────────────────────────────────────────────
    st.markdown("""
    <div class="dashboard-header">
        <h1>🩺 AutoHeal Dashboard</h1>
        <p>Autonomous self-healing data quality pipeline &middot; Detect &rarr; Plan &rarr; Execute &rarr; Validate &rarr; Reflect</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Data loaded? ─────────────────────────────────────────────────
    if "uploaded_data" not in st.session_state:
        st.info("Upload a dataset or load a sample from the sidebar to begin.")
        st.stop()

    df = st.session_state.get("healed_df", st.session_state["uploaded_data"])
    ds_name = st.session_state.get("file_dataset_name", "Dataset")

    # ── Quick stats row ──────────────────────────────────────────────
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Records", f"{len(df):,}")
    q2.metric("Columns", len(df.columns))
    q3.metric("Missing Values", int(df.isnull().sum().sum()))
    q4.metric("Duplicates", int(df.duplicated().sum()))

    # ── Data preview ─────────────────────────────────────────────────
    with st.expander(f"Data Preview  —  {ds_name}", expanded=True):
        st.dataframe(df, height=280, width="stretch")

    # ── Interactive Data Profiler ─────────────────────────────────────
    with st.expander("🔬 Data Profile", expanded=False):
        prof_cols = st.multiselect("Select columns to profile", df.columns.tolist(), default=df.columns[:6].tolist(), key="profiler_cols")
        if prof_cols:
            # Stats table
            stats_rows = []
            for col in prof_cols:
                s = df[col]
                row = {
                    "Column": col,
                    "Type": str(s.dtype),
                    "Nulls": int(s.isna().sum()),
                    "Null%": f"{s.isna().mean()*100:.1f}%",
                    "Unique": s.nunique(),
                }
                if pd.api.types.is_numeric_dtype(s):
                    row.update({"Min": f"{s.min():.2f}", "Max": f"{s.max():.2f}", "Mean": f"{s.mean():.2f}", "Std": f"{s.std():.2f}"})
                else:
                    row.update({"Min": "—", "Max": "—", "Mean": "—", "Std": "—"})
                stats_rows.append(row)
            st.dataframe(pd.DataFrame(stats_rows), hide_index=True, width="stretch")

            # Histogram / value counts
            pc1, pc2 = st.columns(2)
            numeric_prof = [c for c in prof_cols if pd.api.types.is_numeric_dtype(df[c])]
            categ_prof = [c for c in prof_cols if not pd.api.types.is_numeric_dtype(df[c])]
            with pc1:
                if numeric_prof:
                    sel_num = st.selectbox("Numeric distribution", numeric_prof, key="prof_num")
                    fig_hist = px.histogram(df, x=sel_num, nbins=30, color_discrete_sequence=["#6366f1"])
                    fig_hist.update_layout(height=220, margin=dict(t=10,b=10,l=10,r=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#334155"))
                    st.plotly_chart(fig_hist, use_container_width=True)
            with pc2:
                if categ_prof:
                    sel_cat = st.selectbox("Categorical values", categ_prof, key="prof_cat")
                    vc = df[sel_cat].value_counts().head(15)
                    fig_vc = px.bar(x=vc.index.astype(str), y=vc.values, color_discrete_sequence=["#06b6d4"])
                    fig_vc.update_layout(height=220, margin=dict(t=10,b=10,l=10,r=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", xaxis=dict(title="", showgrid=False), yaxis=dict(title="Count", showgrid=True, gridcolor="#334155"))
                    st.plotly_chart(fig_vc, use_container_width=True)

            # Correlation heatmap
            if len(numeric_prof) >= 2:
                corr = df[numeric_prof].corr()
                fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto")
                fig_corr.update_layout(height=300, margin=dict(t=10,b=10,l=10,r=10), paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
                st.plotly_chart(fig_corr, use_container_width=True)

    # ── Heal button ──────────────────────────────────────────────────
    if "healing_report" not in st.session_state:
        if st.button("⚡ Auto-Heal Data", type="primary", use_container_width=True):
            start_time = time.time()
            st.toast("🚀 Starting AutoHeal pipeline...", icon="🩺")
            with st.status("🤖 Running Agentic Pipeline...", expanded=True) as status:
                try:
                    policy = PolicyEngine(dataset_type=dataset_type)
                    # Apply custom rules from session
                    for rule_data in st.session_state.get("custom_rules", []):
                        from core.policy_engine import PolicyRule
                        policy.add_rule(PolicyRule(**rule_data))
                    quality = QualityEngine(
                        weights=Config.QUALITY_WEIGHTS,
                        outlier_std_threshold=Config.QUALITY_RULES["outlier_std_threshold"],
                        policy_engine=policy,
                    )
                    healer = HealingEngine(
                        learning_engine=learning_engine,
                        policy_engine=policy,
                        outlier_std_threshold=Config.QUALITY_RULES["outlier_std_threshold"],
                        max_iterations=Config.REFLECTION_LOOP["max_iterations"],
                        min_improvement=Config.REFLECTION_LOOP["min_improvement_threshold"],
                        convergence_patience=Config.REFLECTION_LOOP["convergence_patience"],
                    )

                    st.write("📜 **Agent 1 · PolicyEngine** — Loading rules...")
                    dataset_id = db.store_dataset(ds_name, df)

                    # Store per-agent data
                    st.session_state.agent_policy_type = dataset_type
                    st.session_state.agent_policy_rules = policy.get_active_rules() if hasattr(policy, 'get_active_rules') else []

                    # Log PolicyEngine
                    db.log_agent_action(
                        dataset_id, agent_name="PolicyEngine",
                        action_type="LOAD_RULES",
                        action_details=f"Loaded '{dataset_type}' preset with domain-specific rules",
                        execution_status="COMPLETED",
                    )

                    st.write(f"✅ PolicyEngine: *{dataset_type}* preset loaded")
                    st.toast(f"📜 PolicyEngine loaded {dataset_type} rules", icon="✅")

                    st.write("🔍 **Agent 2 · QualityEngine** — Scanning...")
                    initial_report = quality.analyze(df, ds_name)
                    st.session_state.agent_initial_report = initial_report

                    # Log QualityEngine
                    n_issues = len(initial_report.get("issues", []))
                    init_score = initial_report.get("quality_score", 0)
                    db.log_agent_action(
                        dataset_id, agent_name="QualityEngine",
                        action_type="INITIAL_SCAN",
                        action_details=(
                            f"Scanned {len(df)} rows x {len(df.columns)} cols. "
                            f"Score: {init_score:.1f}%, Issues: {n_issues}"
                        ),
                        execution_status="COMPLETED",
                    )

                    # Policy violations snapshot
                    policy_violations = policy.check_violations(df)
                    st.session_state.agent_policy_violations = [
                        {"rule": v.rule_name, "column": v.column, "rows": v.affected_rows, "severity": v.severity}
                        for v in policy_violations
                    ]

                    # Log PolicyEngine violations
                    if policy_violations:
                        for v in policy_violations:
                            db.log_agent_action(
                                dataset_id, agent_name="PolicyEngine",
                                action_type="VIOLATION_DETECTED",
                                action_details=f"Rule '{v.rule_name}' violated on {v.column} ({v.affected_rows} rows, {v.severity})",
                                execution_status="COMPLETED",
                            )

                    st.write(f"✅ QualityEngine: Score {init_score:.1f}%, {n_issues} issues")
                    st.toast(f"🔍 Found {n_issues} quality issues", icon="📊")

                    st.write("🔧 **Agent 3 · HealingEngine** — Healing...")
                    # Use async chunked for large files
                    file_size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
                    if file_size_mb > Config.ASYNC_THRESHOLD_MB:
                        st.write(f"📦 Large file ({file_size_mb:.1f} MB) — using chunked processing")
                        report: HealingReport = healer.heal_chunked(
                            df,
                            quality_fn=lambda d: quality.analyze(d, ds_name),
                            chunk_size=Config.BATCH_SIZE,
                            dataset_name=ds_name,
                        )
                    else:
                        report: HealingReport = healer.run_reflection_loop(
                            df,
                            quality_fn=lambda d: quality.analyze(d, ds_name),
                            dataset_name=ds_name,
                        )

                    # Log HealingEngine actions
                    for action in report.strategy_log:
                        db.log_agent_action(
                            dataset_id,
                            agent_name="HealingEngine",
                            action_type=action.get("issue_type", "UNKNOWN"),
                            action_details=(
                                f"{action.get('strategy', '')} on {action.get('column', 'N/A')} "
                                f"(delta: {action.get('quality_delta', 0):+.1f}, "
                                f"rows: {action.get('affected_rows', 0)})"
                            ),
                            execution_status="COMPLETED",
                        )

                    st.write(f"✅ HealingEngine: {report.initial_quality_score:.1f}% → {report.final_quality_score:.1f}%")
                    st.toast(f"🔧 Healed to {report.final_quality_score:.1f}%", icon="✅")

                    st.write("🧠 **Agent 4 · LearningEngine** — Recording...")
                    st.session_state.agent_learning_summary = learning_engine.get_summary()

                    # Log LearningEngine
                    learn_summary = st.session_state.agent_learning_summary
                    db.log_agent_action(
                        dataset_id, agent_name="LearningEngine",
                        action_type="RECORD_STRATEGIES",
                        action_details=(
                            f"Tracked {learn_summary['total_strategies_tracked']} strategies, "
                            f"logged {learn_summary['total_actions_logged']} actions. State persisted to JSON."
                        ),
                        execution_status="COMPLETED",
                    )

                    st.write("✅ LearningEngine: strategies persisted")

                    st.write("💾 **Agent 5 · Database** — Logging...")
                    db.update_dataset_quality_score(
                        dataset_id, report.final_quality_score,
                        processed_data=report.healed_df, status="COMPLETED",
                    )
                    for it in report.iterations:
                        db.log_iteration(dataset_id, it.iteration, {
                            "issues_before": it.issues_before,
                            "issues_after": it.issues_after,
                            "score_before": it.score_before,
                            "score_after": it.score_after,
                        })
                    st.write("✅ Database: results stored")

                    # Store results
                    st.session_state.healed_df = report.healed_df
                    st.session_state.healing_report = report
                    st.session_state.quality_engine = quality
                    # Store df history for undo/rollback
                    st.session_state.df_history = [
                        {"label": "Original", "df": df.copy()},
                    ]
                    if hasattr(report, 'iteration_snapshots'):
                        for i, snap in enumerate(report.iteration_snapshots[1:], 1):
                            st.session_state.df_history.append({"label": f"After Iteration {i}", "df": snap})
                    st.session_state.df_history.append({"label": "Final Healed", "df": report.healed_df.copy()})

                    elapsed = time.time() - start_time
                    status.update(label=f"✅ Pipeline complete in {elapsed:.1f}s", state="complete", expanded=False)
                    st.toast(f"🎉 Pipeline complete in {elapsed:.1f}s!", icon="🎉")
                    st.rerun()

                except Exception as exc:
                    status.update(label="❌ Pipeline failed", state="error")
                    st.toast(f"❌ Error: {exc}", icon="🚨")
                    st.error(f"Processing error: {exc}")

    # ── Results ──────────────────────────────────────────────────────
    if "healing_report" in st.session_state:
        report: HealingReport = st.session_state.healing_report
        healed_df = st.session_state.healed_df

        # ── KPI Row ──────────────────────────────────────────────────
        st.markdown('<div class="section-title">Healing Summary</div>', unsafe_allow_html=True)

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(kpi_card(
                "Initial Score",
                f"{report.initial_quality_score:.1f}%",
            ), unsafe_allow_html=True)
        with k2:
            st.markdown(kpi_card(
                "Final Score",
                f"{report.final_quality_score:.1f}%",
                delta=f"+{report.final_quality_score - report.initial_quality_score:.1f}%",
                delta_up=True,
            ), unsafe_allow_html=True)
        with k3:
            total_initial = report.total_issues_fixed + len(
                st.session_state.quality_engine.analyze(healed_df, ds_name).get("issues", [])
            ) if "quality_engine" in st.session_state else report.total_issues_fixed
            st.markdown(kpi_card(
                "Issues Fixed",
                f"{report.total_issues_fixed} / {total_initial}",
            ), unsafe_allow_html=True)
        with k4:
            st.markdown(kpi_card(
                "Confidence",
                f"{report.confidence_score:.0%}",
            ), unsafe_allow_html=True)
        with k5:
            st.markdown(kpi_card(
                "Iterations",
                str(len(report.iterations)),
            ), unsafe_allow_html=True)

        # Convergence badge
        st.markdown(
            f"Convergence: {convergence_badge(report.convergence_status)}",
            unsafe_allow_html=True,
        )

        # ── Agent Pipeline ─────────────────────────────────────────
        st.markdown('<div class="section-title">🤖 Agent Pipeline Activity</div>', unsafe_allow_html=True)

        # Agent 1: PolicyEngine
        a1, a2 = st.columns(2)
        with a1:
            policy_type = st.session_state.get("agent_policy_type", "general")
            violations = st.session_state.get("agent_policy_violations", [])
            st.markdown(f"""
            <div class="kpi-card" style="text-align:left;">
                <div class="kpi-label">Agent 1 · PolicyEngine</div>
                <div style="color:#818cf8;font-size:1.3rem;font-weight:700;margin:0.4rem 0">📜 Rule Enforcer</div>
                <div style="color:#94a3b8;font-size:0.85rem;line-height:1.6">
                    Preset: <strong style="color:#60a5fa">{policy_type.title()}</strong><br>
                    Violations Found: <strong style="color:{'#f87171' if violations else '#34d399'}">{len(violations)}</strong><br>
                    {''.join(f'<span class="badge badge-red" style="margin:2px;font-size:0.7rem">{v["rule"]} → {v["column"]} ({v["rows"]} rows)</span><br>' for v in violations) if violations else '<span class="badge badge-green" style="font-size:0.7rem">No violations</span>'}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Agent 2: QualityEngine
        with a2:
            init_report = st.session_state.get("agent_initial_report", {})
            dim_scores = init_report.get("dimension_scores", {})
            n_issues = len(init_report.get("issues", []))
            init_score = init_report.get("quality_score", 0)
            st.markdown(f"""
            <div class="kpi-card" style="text-align:left;">
                <div class="kpi-label">Agent 2 · QualityEngine</div>
                <div style="color:#06b6d4;font-size:1.3rem;font-weight:700;margin:0.4rem 0">🔍 Detector</div>
                <div style="color:#94a3b8;font-size:0.85rem;line-height:1.6">
                    Initial Score: <strong style="color:#f1f5f9">{init_score:.1f}%</strong><br>
                    Issues Detected: <strong style="color:#fbbf24">{n_issues}</strong><br>
                    Nulls: <strong style="color:#e2e8f0">{dim_scores.get('nulls', 100):.0f}</strong> · 
                    Duplicates: <strong style="color:#e2e8f0">{dim_scores.get('duplicates', 100):.0f}</strong> · 
                    Outliers: <strong style="color:#e2e8f0">{dim_scores.get('outliers', 100):.0f}</strong> · 
                    Policy: <strong style="color:#e2e8f0">{dim_scores.get('policy_violations', 100):.0f}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

        a3, a4 = st.columns(2)
        # Agent 3: HealingEngine
        with a3:
            strategies_used = list({a.get('strategy', '') for a in report.strategy_log})
            st.markdown(f"""
            <div class="kpi-card" style="text-align:left;">
                <div class="kpi-label">Agent 3 · HealingEngine</div>
                <div style="color:#34d399;font-size:1.3rem;font-weight:700;margin:0.4rem 0">🔧 Healer</div>
                <div style="color:#94a3b8;font-size:0.85rem;line-height:1.6">
                    Iterations: <strong style="color:#f1f5f9">{len(report.iterations)}</strong> · 
                    Actions: <strong style="color:#f1f5f9">{len(report.strategy_log)}</strong><br>
                    Score: <strong style="color:#f87171">{report.initial_quality_score:.1f}%</strong> → 
                    <strong style="color:#34d399">{report.final_quality_score:.1f}%</strong><br>
                    Strategies: {''.join(f'<span class="badge badge-blue" style="margin:2px;font-size:0.7rem">{s}</span> ' for s in strategies_used)}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Agent 4: LearningEngine
        with a4:
            learn_summary = st.session_state.get("agent_learning_summary", {})
            tracked = learn_summary.get("total_strategies_tracked", 0)
            logged = learn_summary.get("total_actions_logged", 0)
            issue_types = list(learn_summary.get("strategies_by_issue", {}).keys())
            st.markdown(f"""
            <div class="kpi-card" style="text-align:left;">
                <div class="kpi-label">Agent 4 · LearningEngine</div>
                <div style="color:#f59e0b;font-size:1.3rem;font-weight:700;margin:0.4rem 0">🧠 Brain</div>
                <div style="color:#94a3b8;font-size:0.85rem;line-height:1.6">
                    Strategies Tracked: <strong style="color:#f1f5f9">{tracked}</strong> · 
                    Actions Logged: <strong style="color:#f1f5f9">{logged}</strong><br>
                    Issue Types Learned: {''.join(f'<span class="badge badge-yellow" style="margin:2px;font-size:0.7rem">{t.replace("_"," ").title()}</span> ' for t in issue_types) if issue_types else '<em style="color:#64748b">None yet</em>'}<br>
                    State: <span class="badge badge-green" style="font-size:0.7rem">Persisted to JSON</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Agent 5: Database
        st.markdown(f"""
        <div class="kpi-card" style="text-align:left;margin-top:0.5rem;">
            <div class="kpi-label">Agent 5 · ProductionDatabase</div>
            <div style="color:#ec4899;font-size:1.3rem;font-weight:700;margin:0.4rem 0">💾 Logger</div>
            <div style="color:#94a3b8;font-size:0.85rem">
                Datasets: <strong style="color:#f1f5f9">{len(db.datasets)}</strong> · 
                Actions: <strong style="color:#f1f5f9">{len(db.actions)}</strong> · 
                Iterations: <strong style="color:#f1f5f9">{len(db.iteration_logs)}</strong> · 
                Strategies: <strong style="color:#f1f5f9">{len(db.strategy_history)}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Health Gauge + Dimension Breakdown ───────────────────────
        st.markdown('<div class="section-title">Quality Breakdown</div>', unsafe_allow_html=True)

        g1, g2 = st.columns([1, 2])
        with g1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=report.final_quality_score,
                delta={"reference": report.initial_quality_score},
                title={"text": "Health Score", "font": {"size": 16, "color": "#94a3b8"}},
                number={"font": {"size": 42, "color": "#f1f5f9"}, "suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#475569"},
                    "bar": {"color": "#3b82f6"},
                    "bgcolor": "#1e293b",
                    "steps": [
                        {"range": [0, 50], "color": "#7f1d1d"},
                        {"range": [50, 80], "color": "#713f12"},
                        {"range": [80, 100], "color": "#065f46"},
                    ],
                    "threshold": {"line": {"color": "#ef4444", "width": 3}, "thickness": 0.8, "value": 90},
                },
            ))
            fig_gauge.update_layout(
                height=280, margin=dict(t=30, b=10, l=30, r=30),
                paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with g2:
            if "quality_engine" in st.session_state:
                qe: QualityEngine = st.session_state.quality_engine
                final_rpt = qe.analyze(healed_df, ds_name)
                dim = final_rpt.get("dimension_scores", {})
                if dim:
                    dim_df = pd.DataFrame([
                        {"Dimension": k.replace("_", " ").title(), "Score": v,
                         "Weight": qe.weights.get(k, 0) * 100}
                        for k, v in dim.items()
                    ])
                    fig = px.bar(
                        dim_df, x="Dimension", y="Score",
                        color="Score", text=dim_df["Weight"].apply(lambda w: f"{w:.0f}%"),
                        color_continuous_scale=["#ef4444", "#eab308", "#22c55e"],
                        range_color=[0, 100],
                    )
                    fig.update_layout(
                        height=280, margin=dict(t=10, b=10, l=10, r=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e8f0", showlegend=False,
                        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#334155"),
                        coloraxis_showscale=False,
                    )
                    fig.update_traces(textposition="outside", textfont_size=11)
                    st.plotly_chart(fig, use_container_width=True)

        # ── Iteration Timeline ───────────────────────────────────────
        if report.iterations:
            st.markdown('<div class="section-title">Reflection Loop Timeline</div>', unsafe_allow_html=True)

            if len(report.iterations) <= 8:
                # Compact timeline
                for it in report.iterations:
                    done = it.issues_after == 0
                    cls = "timeline-item-done" if done else ""
                    actions_str = ", ".join(
                        f"{a['strategy']}" for a in it.actions_taken[:3]
                    ) if it.actions_taken else "no actions"
                    st.markdown(f"""
                    <div class="timeline-item {cls}">
                        <div class="timeline-iter">Iteration {it.iteration}</div>
                        <div class="timeline-detail">
                            Score {it.score_before:.1f} &rarr; {it.score_after:.1f}
                            &nbsp;&middot;&nbsp; Issues {it.issues_before} &rarr; {it.issues_after}
                            &nbsp;&middot;&nbsp; <em>{actions_str}</em>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                # Table for many iterations
                iter_rows = [{
                    "Iter": it.iteration,
                    "Score Before": round(it.score_before, 1),
                    "Score After": round(it.score_after, 1),
                    "Issues": f"{it.issues_before} -> {it.issues_after}",
                    "Actions": len(it.actions_taken),
                } for it in report.iterations]
                st.dataframe(pd.DataFrame(iter_rows), hide_index=True, width="stretch")

            # Score progression chart for 2+ iterations
            if len(report.iterations) > 1:
                prog_df = pd.DataFrame([{
                    "Iteration": it.iteration,
                    "Score": it.score_after,
                } for it in report.iterations])
                fig_line = px.area(
                    prog_df, x="Iteration", y="Score",
                    color_discrete_sequence=["#3b82f6"],
                )
                fig_line.update_layout(
                    height=200, margin=dict(t=10, b=10, l=10, r=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#94a3b8",
                    xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#334155", range=[0, 105]),
                )
                st.plotly_chart(fig_line, use_container_width=True)

        # ── Issue Distribution ───────────────────────────────────────
        if report.strategy_log:
            st.markdown('<div class="section-title">Issue Distribution & Strategy Decisions</div>', unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                issue_counts = {}
                for a in report.strategy_log:
                    t = a["issue_type"].replace("_", " ").title()
                    issue_counts[t] = issue_counts.get(t, 0) + a.get("affected_rows", 0)
                if issue_counts:
                    fig_pie = px.pie(
                        names=list(issue_counts.keys()),
                        values=list(issue_counts.values()),
                        color_discrete_sequence=["#3b82f6", "#8b5cf6", "#ec4899", "#f59e0b", "#10b981"],
                        hole=0.45,
                    )
                    fig_pie.update_layout(
                        height=260, margin=dict(t=10, b=10, l=10, r=10),
                        paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                        legend=dict(font=dict(size=11)),
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

            with c2:
                strat_df = pd.DataFrame(report.strategy_log)
                display_cols = ["issue_type", "column", "strategy", "quality_delta", "affected_rows"]
                available = [c for c in display_cols if c in strat_df.columns]
                st.dataframe(strat_df[available], hide_index=True, width="stretch")

        # ── Undo / Rollback ───────────────────────────────────────────
        if "df_history" in st.session_state and len(st.session_state.df_history) > 1:
            st.markdown('<div class="section-title">⏪ Undo / Rollback</div>', unsafe_allow_html=True)
            history = st.session_state.df_history
            labels = [h["label"] for h in history]
            uc1, uc2, uc3 = st.columns([3, 1, 1])
            with uc1:
                selected_snap = st.select_slider("Restore to snapshot", options=labels, value=labels[-1], key="snap_slider")
            with uc2:
                if st.button("⏪ Undo Last", use_container_width=True):
                    if len(history) > 2:
                        snap = history[-2]
                        st.session_state.healed_df = snap["df"].copy()
                        st.toast(f"Rolled back to: {snap['label']}", icon="⏪")
                        st.rerun()
            with uc3:
                if st.button("🔄 Reset to Original", use_container_width=True):
                    st.session_state.healed_df = history[0]["df"].copy()
                    st.session_state.pop("healing_report", None)
                    st.toast("Reset to original data", icon="🔄")
                    st.rerun()

            # Apply slider selection
            if selected_snap != labels[-1]:
                idx = labels.index(selected_snap)
                if st.button(f"Apply: {selected_snap}", type="primary"):
                    st.session_state.healed_df = history[idx]["df"].copy()
                    st.toast(f"Restored to: {selected_snap}", icon="✅")
                    st.rerun()

        # ── Before vs After (Enhanced Cell-Level Diff) ───────────────
        if "uploaded_data" in st.session_state:
            st.markdown('<div class="section-title">🔍 Before vs After (Cell Diff)</div>', unsafe_allow_html=True)
            original_df = st.session_state["uploaded_data"]

            # Per-column change summary
            change_rows = []
            for col in healed_df.columns:
                if col in original_df.columns:
                    orig = original_df[col].reset_index(drop=True)
                    healed_col = healed_df[col].reset_index(drop=True)
                    common_len = min(len(orig), len(healed_col))
                    orig_slice = orig.iloc[:common_len]
                    heal_slice = healed_col.iloc[:common_len]

                    diff_mask = (orig_slice != heal_slice) | (orig_slice.isna() != heal_slice.isna())
                    modified = int(diff_mask.sum())
                    if modified > 0:
                        change_rows.append({
                            "Column": col,
                            "Modified Cells": modified,
                            "% Changed": f"{modified / common_len * 100:.1f}%",
                        })

            if change_rows:
                bc1, bc2 = st.columns([1, 2])
                with bc1:
                    st.dataframe(pd.DataFrame(change_rows), hide_index=True, width="stretch")
                with bc2:
                    chg_df = pd.DataFrame(change_rows)
                    fig_bar = px.bar(
                        chg_df, x="Column", y="Modified Cells",
                        color="Modified Cells",
                        color_continuous_scale=["#3b82f6", "#ef4444"],
                    )
                    fig_bar.update_layout(
                        height=220, margin=dict(t=10, b=10, l=10, r=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e8f0", showlegend=False, coloraxis_showscale=False,
                        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#334155"),
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

                # Cell-level diff view with color highlighting
                with st.expander("🔍 Cell-Level Diff (Changed Rows Only)"):
                    common_len = min(len(original_df), len(healed_df))
                    diff_any = pd.DataFrame(False, index=range(common_len), columns=healed_df.columns)
                    for col in healed_df.columns:
                        if col in original_df.columns:
                            o = original_df[col].iloc[:common_len].reset_index(drop=True)
                            h = healed_df[col].iloc[:common_len].reset_index(drop=True)
                            diff_any[col] = (o != h) | (o.isna() != h.isna())
                    changed_idx = diff_any.any(axis=1)
                    if changed_idx.any():
                        sample_idx = changed_idx[changed_idx].index[:20]

                        diff_view_mode = st.radio("View mode", ["Changed Only", "Side by Side"], horizontal=True, key="diff_mode")

                        if diff_view_mode == "Side by Side":
                            dc1, dc2 = st.columns(2)
                            with dc1:
                                st.caption("❌ Before (Original)")
                                st.dataframe(original_df.iloc[sample_idx], height=200, width="stretch")
                            with dc2:
                                st.caption("✅ After (Healed)")
                                st.dataframe(healed_df.iloc[sample_idx], height=200, width="stretch")
                        else:
                            # Show only changed cells with highlighting
                            merged = healed_df.iloc[sample_idx].copy()
                            for col in merged.columns:
                                if col in original_df.columns:
                                    orig_vals = original_df[col].iloc[sample_idx].reset_index(drop=True)
                                    heal_vals = merged[col].reset_index(drop=True)
                                    changed = (orig_vals != heal_vals) | (orig_vals.isna() != heal_vals.isna())
                                    for i in changed[changed].index:
                                        merged.iloc[i, merged.columns.get_loc(col)] = f"✅ {heal_vals.iloc[i]}"
                            st.dataframe(merged, height=250, width="stretch")
                    else:
                        st.success("No cells differ between original and healed data.")

        # ── Download ─────────────────────────────────────────────────
        st.markdown('<div class="section-title">Export</div>', unsafe_allow_html=True)

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.download_button(
                "CSV", healed_df.to_csv(index=False),
                file_name=f"{ds_name}_healed.csv", mime="text/csv",
                use_container_width=True,
            )
        with d2:
            buf = BytesIO()
            healed_df.to_excel(buf, index=False, engine="openpyxl")
            buf.seek(0)
            st.download_button(
                "Excel", buf,
                file_name=f"{ds_name}_healed.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with d3:
            st.download_button(
                "JSON", healed_df.to_json(orient="records", indent=2),
                file_name=f"{ds_name}_healed.json", mime="application/json",
                use_container_width=True,
            )
        # Rec #9: HTML report export
        with d4:
            html_report = _generate_html_report(report, ds_name, healed_df)
            st.download_button(
                "Report", html_report,
                file_name=f"{ds_name}_report.html", mime="text/html",
                use_container_width=True,
            )

        # ── Pipeline Monitoring & Action Log ─────────────────────────
        st.markdown('<div class="section-title">Monitoring & Logs</div>', unsafe_allow_html=True)
        
        with st.expander("📊 Pipeline Monitoring", expanded=False):
            ds_summary = db.get_dataset_summary()
            if not ds_summary.empty:
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric("Total Datasets", len(ds_summary))
                with m2:
                    avg_quality = ds_summary['DataQualityScore'].mean()
                    st.metric("Avg Quality Score", f"{avg_quality:.1f}%")
                with m3:
                    total_issues = ds_summary['IssuesFound'].sum() if 'IssuesFound' in ds_summary.columns else 0
                    st.metric("Total Issues Found", int(total_issues))
                with m4:
                    processing_count = len(ds_summary[ds_summary['Status'] == 'PROCESSING'])
                    st.metric("Currently Processing", processing_count)
                
                st.markdown("**Processing History**")
                st.dataframe(ds_summary, hide_index=True, width="stretch")
                
                if len(ds_summary) > 1:
                    fig_trend = px.line(
                        ds_summary.sort_values('ProcessingTimestamp'),
                        x='ProcessingTimestamp',
                        y='DataQualityScore',
                        title="Data Health Trend Over Time",
                        color_discrete_sequence=["#34d399"]
                    )
                    fig_trend.update_layout(
                        height=250, margin=dict(t=30, b=10, l=10, r=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e8f0",
                        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#334155")
                    )
                    st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("No datasets processed yet.")

        with st.expander("📋 Action Log", expanded=False):
            actions_df = db.get_agent_actions()
            if not actions_df.empty:
                a1, a2, a3, a4 = st.columns(4)
                with a1:
                    st.metric("Total Actions", len(actions_df))
                with a2:
                    completed_actions = len(actions_df[actions_df['ExecutionStatus'] == 'COMPLETED'])
                    st.metric("Completed", completed_actions)
                with a3:
                    pending_actions = len(actions_df[actions_df['ExecutionStatus'].isin(['PENDING_APPROVAL', 'EXECUTING'])])
                    st.metric("Pending", pending_actions)
                with a4:
                    unique_agents = actions_df['AgentName'].nunique()
                    st.metric("Active Agents", unique_agents)
                
                st.markdown("**Recent Actions**")
                for _, action in actions_df.head(10).iterrows():
                    status_col = "#34d399" if action['ExecutionStatus'] == 'COMPLETED' else "#f59e0b" if action['ExecutionStatus'] in ['PENDING_APPROVAL', 'EXECUTING'] else "#ef4444"
                    st.markdown(f"""
                    <div style="border-bottom:1px solid #334155; padding:0.5rem 0;">
                        <div style="display:flex; justify-content:space-between;">
                            <strong><span style="color:#60a5fa">{action['AgentName']}</span>: {action['ActionType']}</strong>
                            <span style="color:{status_col}; font-weight:bold; font-size:0.9rem;">{action['ExecutionStatus']}</span>
                        </div>
                        <div style="color:#94a3b8; font-size:0.85rem; margin-top:0.2rem;">
                            {action['ActionTimestamp'].strftime('%H:%M:%S')} &middot; {str(action['ActionDetails'])[:120]}{'...' if len(str(action['ActionDetails'])) > 120 else ''}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No actions logged yet.")

        # ── Drift Detection ──────────────────────────────────────
        with st.expander("🎯 Drift Detection", expanded=False):
            ds_summary = db.get_dataset_summary()
            if len(ds_summary) >= 2:
                ds_names = ds_summary['DatasetName'].tolist()
                ds_ids = ds_summary['ID'].tolist()
                dc1, dc2 = st.columns(2)
                with dc1:
                    ds_a_idx = st.selectbox("Dataset A", range(len(ds_names)), format_func=lambda i: f"{ds_ids[i]}. {ds_names[i]}", key="drift_a")
                with dc2:
                    ds_b_idx = st.selectbox("Dataset B", range(len(ds_names)), index=min(1, len(ds_names)-1), format_func=lambda i: f"{ds_ids[i]}. {ds_names[i]}", key="drift_b")

                if st.button("🎯 Compare Drift", use_container_width=True):
                    df_a = db.get_processed_data(ds_ids[ds_a_idx])
                    df_b = db.get_processed_data(ds_ids[ds_b_idx])
                    if df_a is not None and df_b is not None:
                        drift = DriftEngine()
                        drift_report = drift.compare(df_a, df_b, ds_names[ds_a_idx], ds_names[ds_b_idx])
                        st.info(drift_report.summary)

                        if drift_report.column_drifts:
                            drift_data = [{
                                "Column": cd.column,
                                "Drift %": round(cd.drift_score, 1),
                                "Significant": "⚠️" if cd.significant else "✅",
                                "Null Rate Δ": f"{(cd.null_rate_after - cd.null_rate_before)*100:+.1f}%",
                            } for cd in drift_report.column_drifts]
                            st.dataframe(pd.DataFrame(drift_data), hide_index=True, width="stretch")

                            # Radar chart
                            sig_drifts = [cd for cd in drift_report.column_drifts if cd.drift_score > 0]
                            if sig_drifts:
                                fig_radar = go.Figure(go.Scatterpolar(
                                    r=[cd.drift_score for cd in sig_drifts[:10]],
                                    theta=[cd.column for cd in sig_drifts[:10]],
                                    fill='toself',
                                    line=dict(color='#6366f1'),
                                    fillcolor='rgba(99,102,241,0.2)',
                                ))
                                fig_radar.update_layout(
                                    polar=dict(bgcolor='rgba(0,0,0,0)', radialaxis=dict(gridcolor='#334155', range=[0, 100])),
                                    height=300, margin=dict(t=30,b=30,l=60,r=60),
                                    paper_bgcolor='rgba(0,0,0,0)', font_color='#e2e8f0',
                                )
                                st.plotly_chart(fig_radar, use_container_width=True)
                    else:
                        st.warning("One or both datasets have no processed data.")
            else:
                st.info("Process at least 2 datasets to enable drift detection.")

    # ── Batch Processing ──────────────────────────────────────────
    st.markdown('<div class="section-title">📦 Batch Processing</div>', unsafe_allow_html=True)
    batch_files = st.file_uploader("Upload multiple files", type=["csv", "xlsx", "json"], accept_multiple_files=True, key="batch_upload")
    if batch_files and len(batch_files) > 1:
        if st.button(f"⚡ Batch Heal {len(batch_files)} Files", type="primary", use_container_width=True):
            batch_results = []
            batch_progress = st.progress(0)
            for i, bf in enumerate(batch_files):
                batch_progress.progress((i) / len(batch_files), text=f"Processing {bf.name}...")
                bdf, berr = load_uploaded_file(bf)
                if bdf is not None:
                    bname = bf.name.rsplit('.', 1)[0]
                    btype = detect_dataset_type(bdf)
                    bpolicy = PolicyEngine(dataset_type=btype)
                    bquality = QualityEngine(weights=Config.QUALITY_WEIGHTS, outlier_std_threshold=Config.QUALITY_RULES["outlier_std_threshold"], policy_engine=bpolicy)
                    bhealer = HealingEngine(learning_engine=learning_engine, policy_engine=bpolicy)
                    bid = db.store_dataset(bname, bdf)
                    breport = bhealer.run_reflection_loop(bdf, quality_fn=lambda d: bquality.analyze(d, bname), dataset_name=bname)
                    db.update_dataset_quality_score(bid, breport.final_quality_score, processed_data=breport.healed_df, status="COMPLETED")
                    batch_results.append({
                        "File": bf.name, "Rows": len(bdf),
                        "Initial": f"{breport.initial_quality_score:.1f}%",
                        "Final": f"{breport.final_quality_score:.1f}%",
                        "Fixed": breport.total_issues_fixed,
                        "healed_df": breport.healed_df,
                    })
                    st.toast(f"✅ {bf.name} healed!", icon="📊")
                else:
                    batch_results.append({"File": bf.name, "Rows": 0, "Initial": "Error", "Final": berr, "Fixed": 0})
            batch_progress.progress(1.0, text="All files processed!")

            # Batch summary
            summary_df = pd.DataFrame([{k: v for k, v in r.items() if k != "healed_df"} for r in batch_results])
            st.dataframe(summary_df, hide_index=True, width="stretch")

            # ZIP download of all healed files
            zip_buf = BytesIO()
            with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
                for r in batch_results:
                    if "healed_df" in r:
                        csv_data = r["healed_df"].to_csv(index=False)
                        zf.writestr(f"{r['File'].rsplit('.', 1)[0]}_healed.csv", csv_data)
            zip_buf.seek(0)
            st.download_button("📥 Download All (ZIP)", zip_buf, file_name="batch_healed.zip", mime="application/zip", use_container_width=True)
            st.toast("🎉 Batch processing complete!", icon="🎉")

# =========================================================================
# SETTINGS PAGE
# =========================================================================
elif page == "Settings":
    st.markdown("""
    <div class="dashboard-header">
        <h1>⚙️ Settings & System Health</h1>
        <p>Real-time system status, configuration, and AI learning insights</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Visual status cards ──
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f"""
        <div class="status-card">
            <div><span class="status-dot status-dot-green"></span><strong style="color:#34d399">Database</strong></div>
            <div style="color:#94a3b8;font-size:0.8rem;margin-top:0.3rem">Active · {Config.STORAGE_MODE.upper()}</div>
        </div>""", unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="status-card">
            <div><span class="status-dot status-dot-green"></span><strong style="color:#34d399">Engines</strong></div>
            <div style="color:#94a3b8;font-size:0.8rem;margin-top:0.3rem">All Operational</div>
        </div>""", unsafe_allow_html=True)
    with s3:
        st.markdown(f"""
        <div class="status-card">
            <div><span class="status-dot status-dot-blue"></span><strong style="color:#60a5fa">Policy</strong></div>
            <div style="color:#94a3b8;font-size:0.8rem;margin-top:0.3rem">{dataset_type.title()} Preset</div>
        </div>""", unsafe_allow_html=True)
    with s4:
        summary = learning_engine.get_summary()
        st.markdown(f"""
        <div class="status-card">
            <div><span class="status-dot status-dot-blue"></span><strong style="color:#60a5fa">Learning</strong></div>
            <div style="color:#94a3b8;font-size:0.8rem;margin-top:0.3rem">{summary['total_strategies_tracked']} Strategies</div>
        </div>""", unsafe_allow_html=True)

    # ── Config (visual) ──
    st.markdown('<div class="section-title">Configuration</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        # Quality weights as donut chart
        w = Config.QUALITY_WEIGHTS
        fig_w = px.pie(
            names=[k.replace("_", " ").title() for k in w.keys()],
            values=list(w.values()),
            hole=0.55,
            color_discrete_sequence=["#6366f1", "#3b82f6", "#06b6d4", "#8b5cf6"],
        )
        fig_w.update_layout(
            title=dict(text="Quality Weights", font=dict(size=14, color="#94a3b8")),
            height=260, margin=dict(t=40, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
            legend=dict(font=dict(size=11)),
        )
        st.plotly_chart(fig_w, use_container_width=True)

    with c2:
        config_items = [
            ("Max Iterations", str(Config.REFLECTION_LOOP["max_iterations"]), "🔄"),
            ("Min Improvement", f"{Config.REFLECTION_LOOP['min_improvement_threshold']}%", "📈"),
            ("Convergence Patience", str(Config.REFLECTION_LOOP["convergence_patience"]), "⏳"),
            ("Outlier Threshold", f"{Config.QUALITY_RULES['outlier_std_threshold']}σ", "📊"),
            ("Max File Size", f"{Config.MAX_FILE_SIZE_MB} MB", "📁"),
            ("Batch Size", f"{Config.BATCH_SIZE:,}", "⚡"),
        ]
        for name, val, icon in config_items:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;padding:0.45rem 0;'
                f'border-bottom:1px solid #1e293b;">'
                f'<span style="color:#94a3b8">{icon} {name}</span>'
                f'<span style="color:#e2e8f0;font-weight:600">{val}</span></div>',
                unsafe_allow_html=True,
            )

    # ── Learning Engine (visual) ──
    st.markdown('<div class="section-title">Learning Engine</div>', unsafe_allow_html=True)

    l1, l2, l3 = st.columns(3)
    l1.metric("Strategies Tracked", summary["total_strategies_tracked"])
    l2.metric("Actions Logged", summary["total_actions_logged"])
    l3.metric("Issue Types", len(summary.get("strategies_by_issue", {})))

    if summary["strategies_by_issue"]:
        # Strategy performance radar chart
        all_strats = []
        for issue_type, strategies in summary["strategies_by_issue"].items():
            for s in strategies:
                all_strats.append({
                    "Strategy": f"{s['strategy']}",
                    "Issue": issue_type.replace("_", " ").title(),
                    "Success Rate": s["success_rate"] * 100,
                    "Reward": s["reward_score"],
                })

        if all_strats:
            strat_df = pd.DataFrame(all_strats)
            fig_strat = px.bar(
                strat_df, x="Strategy", y="Success Rate", color="Issue",
                color_discrete_sequence=["#6366f1", "#3b82f6", "#06b6d4", "#8b5cf6", "#ec4899"],
                text="Success Rate",
            )
            fig_strat.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
            fig_strat.update_layout(
                height=300, margin=dict(t=20, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#1e293b", range=[0, 120]),
                legend=dict(orientation="h", y=-0.15),
            )
            st.plotly_chart(fig_strat, use_container_width=True)

        for issue_type, strategies in summary["strategies_by_issue"].items():
            with st.expander(f"📋 {issue_type.replace('_', ' ').title()}"):
                st.dataframe(pd.DataFrame(strategies), hide_index=True, width="stretch")

    # ── Storage ──
    st.markdown('<div class="section-title">Storage</div>', unsafe_allow_html=True)
    db1, db2, db3, db4 = st.columns(4)
    db1.metric("Datasets", len(db.datasets))
    db2.metric("Actions", len(db.actions))
    db3.metric("Strategies", len(db.strategy_history))
    db4.metric("Iterations", len(db.iteration_logs))
    st.caption(f"Mode: **{Config.STORAGE_MODE}** | Path: `{Config.SQLITE_DB_PATH if Config.STORAGE_MODE == 'sqlite' else 'N/A'}`")

    # ── Custom Policy Rule Builder ──
    st.markdown('<div class="section-title">🛠️ Custom Policy Rules</div>', unsafe_allow_html=True)

    if "custom_rules" not in st.session_state:
        st.session_state.custom_rules = []

    with st.form("add_custom_rule", clear_on_submit=True):
        st.markdown("**Add Custom Rule**")
        cr1, cr2, cr3 = st.columns(3)
        with cr1:
            rule_name = st.text_input("Rule Name", placeholder="e.g. positive_salary")
        with cr2:
            col_pattern = st.text_input("Column Pattern", placeholder="e.g. salary or * for all")
        with cr3:
            rule_type = st.selectbox("Rule Type", ["range", "positive", "non_negative"])

        cr4, cr5, cr6 = st.columns(3)
        with cr4:
            min_val = st.number_input("Min (for range)", value=0.0)
        with cr5:
            max_val = st.number_input("Max (for range)", value=100.0)
        with cr6:
            severity = st.selectbox("Severity", ["HIGH", "MEDIUM", "LOW"])

        rule_desc = st.text_input("Description", placeholder="e.g. Salary must be positive")

        if st.form_submit_button("➕ Add Rule", use_container_width=True):
            if rule_name and col_pattern:
                params = {"min": min_val, "max": max_val} if rule_type == "range" else {}
                new_rule = {
                    "name": rule_name,
                    "column_pattern": col_pattern,
                    "rule_type": rule_type,
                    "params": params,
                    "description": rule_desc or f"{rule_type} check on {col_pattern}",
                    "severity": severity,
                }
                st.session_state.custom_rules.append(new_rule)
                st.toast(f"✅ Rule '{rule_name}' added!", icon="🛠️")
                st.rerun()
            else:
                st.warning("Name and Column Pattern are required.")

    # Display active custom rules
    if st.session_state.custom_rules:
        st.markdown("**Active Custom Rules:**")
        rules_df = pd.DataFrame(st.session_state.custom_rules)
        display_cols = [c for c in ["name", "column_pattern", "rule_type", "severity", "description"] if c in rules_df.columns]
        st.dataframe(rules_df[display_cols], hide_index=True, width="stretch")

        if st.button("🗑️ Clear All Custom Rules", use_container_width=True):
            st.session_state.custom_rules = []
            st.toast("Custom rules cleared", icon="🗑️")
            st.rerun()
    else:
        st.caption("No custom rules defined. Add rules above — they'll be applied on the next Auto-Heal run.")

