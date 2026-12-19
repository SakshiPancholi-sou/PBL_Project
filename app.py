"""
app.py — Electricity Usage & Bill Forecaster (Gujarat)
Two-tab Streamlit Dashboard:
  Tab 1 : Bill Predictor & Logger
  Tab 2 : Usage History & Analytics
"""

import calendar
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Project root on sys.path so `src` package imports work
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.db import fetch_logs, init_db, insert_log
from src.tariff import calculate_bill

MODEL_PATH = _ROOT / "models" / "energy_model.joblib"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Electricity Bill Forecaster — Gujarat",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Blue / White professional theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ---- Global ---- */
html, body, [class*="css"] { font-family: 'Segoe UI', system-ui, sans-serif; }

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1565C0 0%, #1976D2 60%, #1E88E5 100%);
    color: white;
}
section[data-testid="stSidebar"] * { color: white !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stRadio label { color: white !important; }

/* ---- Main header ---- */
.main-header {
    background: linear-gradient(90deg, #1565C0, #1976D2);
    color: white;
    padding: 18px 24px;
    border-radius: 10px;
    margin-bottom: 20px;
}
.main-header h1 { margin: 0; font-size: 1.8rem; color: white; }
.main-header p  { margin: 4px 0 0 0; font-size: 0.95rem; opacity: 0.9; }

/* ---- Metric cards ---- */
.bill-card {
    background: #F8FBFF;
    border: 1px solid #BBDEFB;
    border-radius: 10px;
    padding: 20px 24px;
}
.bill-row {
    display: flex;
    justify-content: space-between;
    padding: 6px 0;
    border-bottom: 1px solid #E3F2FD;
    font-size: 0.95rem;
}
.bill-row:last-child { border-bottom: none; }
.bill-label { color: #37474F; }
.bill-amount { font-weight: 600; color: #1565C0; }
.bill-total {
    display: flex;
    justify-content: space-between;
    padding: 10px 0 2px 0;
    font-size: 1.15rem;
    font-weight: 700;
    color: #1565C0;
    border-top: 2px solid #1565C0;
    margin-top: 6px;
}
.kwh-badge {
    background: #E3F2FD;
    border-left: 4px solid #1565C0;
    border-radius: 6px;
    padding: 10px 16px;
    font-size: 1.05rem;
    color: #1565C0;
    font-weight: 600;
    margin-bottom: 12px;
}
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #1565C0;
    margin: 16px 0 8px 0;
    border-bottom: 2px solid #E3F2FD;
    padding-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Auto-train if model is missing
# ---------------------------------------------------------------------------
def ensure_model():
    """Check for model; auto-train with spinner if missing."""
    if not MODEL_PATH.exists():
        st.warning(
            "⚠️ Trained model not found. Running training automatically — this may take ~30 seconds…"
        )
        with st.spinner("Training Random Forest model on synthetic Gujarat data…"):
            result = subprocess.run(
                [sys.executable, str(_ROOT / "src" / "train.py")],
                capture_output=True,
                text=True,
            )
        if result.returncode != 0:
            st.error(f"Training failed:\n{result.stderr}")
            st.stop()
        st.success("✅ Model trained and saved successfully!")
        st.rerun()

# ---------------------------------------------------------------------------
# Season auto-detect (design decision #3)
# ---------------------------------------------------------------------------
def detect_season() -> str:
    month = datetime.now().month
    if month in (3, 4, 5, 6):
        return "Summer"
    elif month in (11, 12, 1, 2):
        return "Winter"
    else:
        return "Monsoon"

# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
init_db()
ensure_model()

# Import predictor AFTER model is confirmed to exist
from src.predictor import predict_kwh  # noqa: E402

# ---------------------------------------------------------------------------
# App header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>⚡ Electricity Usage &amp; Bill Forecaster</h1>
    <p>Gujarat, India — Torrent Power (Ahmedabad RGP) &amp; UGVCL (Urban RGPU)</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — Household Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏠 Household Setup")
    st.markdown("---")

    provider = st.selectbox(
        "📡 Electricity Provider",
        options=["Torrent Power (Ahmedabad)", "UGVCL (Urban)"],
    )
    is_torrent = provider.startswith("Torrent")
    provider_key = "Torrent Power" if is_torrent else "UGVCL"

    # Phase / Load selector (design decision #1)
    if is_torrent:
        phase_label = st.radio(
            "🔌 Connection Phase",
            options=["1-Phase", "3-Phase"],
            horizontal=True,
        )
        phase_or_load = phase_label          # str "1-Phase" / "3-Phase"
        phase_display = phase_label
    else:
        sanctioned_kw = st.slider(
            "🔋 Sanctioned Load (kW)",
            min_value=1, max_value=10, value=2, step=1,
        )
        phase_or_load = sanctioned_kw        # int
        phase_display = f"{sanctioned_kw} kW"

    occupants = st.slider("👥 Household Members", 1, 6, 3)

    # Season with auto-detect default (design decision #3)
    auto_season = detect_season()
    season_index = ["Summer", "Winter", "Monsoon"].index(auto_season)
    season = st.selectbox(
        "🌤️ Season",
        options=["Summer", "Winter", "Monsoon"],
        index=season_index,
        help="Auto-detected from current month. Override to simulate different seasons.",
    )
    st.caption(f"📅 Auto-detected: **{auto_season}** (current month)")

    st.markdown("---")
    st.markdown("### 💡 Appliance Usage")

    ac_hours = st.slider("❄️ Air Conditioner (hrs/day)", 0.0, 12.0, 4.0 if season == "Summer" else 0.5, 0.5)
    fan_hours = st.slider("🌀 Ceiling Fan (hrs/day)", 0.0, 24.0, 8.0, 0.5)

    # Fridge — read-only 24h, with count selector (design decision #2)
    num_fridges = st.radio("🧊 Refrigerators", options=[0, 1, 2], index=1, horizontal=True)
    st.info(f"🧊 Fridge runtime: **24 h/day** (always on) × {num_fridges} unit(s)")

    geyser_hours = st.slider("🚿 Geyser / Water Heater (hrs/day)", 0.0, 4.0, 1.5 if season == "Winter" else 0.0, 0.5)
    washing_hours = st.slider("🫧 Washing Machine (hrs/day)", 0.0, 4.0, 1.0, 0.5)

# ---------------------------------------------------------------------------
# Session state for last prediction
# ---------------------------------------------------------------------------
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab1, tab2 = st.tabs(["🧾 Bill Predictor & Logger", "📊 Usage History & Analytics"])

# ===========================================================================
# TAB 1 — Bill Predictor & Logger
# ===========================================================================
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-title">🔢 Appliance Usage Summary</div>', unsafe_allow_html=True)

        summary_data = {
            "Appliance": ["Air Conditioner", "Ceiling Fan",
                          f"Refrigerator ×{num_fridges}", "Geyser / Heater", "Washing Machine"],
            "Hrs/Day":   [ac_hours, fan_hours, "24.0 (always on)", geyser_hours, washing_hours],
            "Watt (W)":  [1500, 75, 150, 2000, 500],
        }
        df_summary = pd.DataFrame(summary_data)
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        st.markdown("---")
        predict_btn = st.button("⚡ Predict Bill", use_container_width=True, type="primary")

    with col_right:
        if predict_btn:
            inputs = {
                "occupants":     occupants,
                "season":        season,
                "num_fridges":   num_fridges,
                "ac_hours":      ac_hours,
                "fan_hours":     fan_hours,
                "geyser_hours":  geyser_hours,
                "washing_hours": washing_hours,
            }

            with st.spinner("Calculating…"):
                predicted_kwh = predict_kwh(inputs)
                bill = calculate_bill(predicted_kwh, provider_key, phase_or_load)

            st.session_state.last_prediction = {
                "inputs":         inputs,
                "predicted_kwh":  predicted_kwh,
                "bill":           bill,
                "provider":       provider_key,
                "phase_display":  phase_display,
            }

        pred = st.session_state.last_prediction
        if pred:
            st.markdown('<div class="section-title">📋 Itemized Bill Receipt</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="kwh-badge">📈 Predicted Monthly Consumption: '
                f'<span>{pred["predicted_kwh"]} kWh</span></div>',
                unsafe_allow_html=True
            )

            bill = pred["bill"]
            st.markdown(f"""
<div class="bill-card">
  <div class="bill-row">
    <span class="bill-label">Provider</span>
    <span class="bill-amount">{pred['provider']}</span>
  </div>
  <div class="bill-row">
    <span class="bill-label">Phase / Load</span>
    <span class="bill-amount">{pred['phase_display']}</span>
  </div>
  <div class="bill-row">
    <span class="bill-label">Season</span>
    <span class="bill-amount">{season}</span>
  </div>
  <div class="bill-row">
    <span class="bill-label">Energy Charge (Slab-wise)</span>
    <span class="bill-amount">₹ {bill['energy_charge']:,.2f}</span>
  </div>
  <div class="bill-row">
    <span class="bill-label">FPPAS (₹2.50 × {pred['predicted_kwh']} units)</span>
    <span class="bill-amount">₹ {bill['fppas']:,.2f}</span>
  </div>
  <div class="bill-row">
    <span class="bill-label">Fixed / Demand Charge</span>
    <span class="bill-amount">₹ {bill['fixed_charge']:,.2f}</span>
  </div>
  <div class="bill-row">
    <span class="bill-label">Government Electricity Duty (15%)</span>
    <span class="bill-amount">₹ {bill['electricity_duty']:,.2f}</span>
  </div>
  <div class="bill-total">
    <span>TOTAL BILL</span>
    <span>₹ {bill['total']:,.2f}</span>
  </div>
</div>
""", unsafe_allow_html=True)

            st.markdown("")
            if st.button("💾 Save to History", use_container_width=True):
                record = {
                    "provider":             pred["provider"],
                    "phase":                pred["phase_display"],
                    "occupants":            occupants,
                    "season":               season,
                    "ac_hours":             ac_hours,
                    "fan_hours":            fan_hours,
                    "num_fridges":          num_fridges,
                    "fridge_hours":         24.0,
                    "geyser_hours":         geyser_hours,
                    "washing_hours":        washing_hours,
                    "predicted_kwh":        pred["predicted_kwh"],
                    "energy_charge_inr":    bill["energy_charge"],
                    "fppas_inr":            bill["fppas"],
                    "fixed_charge_inr":     bill["fixed_charge"],
                    "electricity_duty_inr": bill["electricity_duty"],
                    "total_bill_inr":       bill["total"],
                }
                insert_log(record)
                st.success("✅ Record saved to history!")
        else:
            st.info("👈 Configure your household in the sidebar and click **⚡ Predict Bill**.")

# ===========================================================================
# TAB 2 — Usage History & Analytics
# ===========================================================================
with tab2:
    df = fetch_logs()

    if df.empty:
        st.info("📂 No history yet. Go to **Bill Predictor & Logger** tab, predict a bill and click **Save to History**.")
    else:
        # ---- Summary metrics row ------------------------------------------------
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📋 Total Records", len(df))
        m2.metric("⚡ Avg Monthly kWh", f"{df['predicted_kwh'].mean():.1f}")
        m3.metric("💰 Avg Bill (₹)", f"₹ {df['total_bill_inr'].mean():,.0f}")
        m4.metric("📈 Max Bill (₹)", f"₹ {df['total_bill_inr'].max():,.0f}")

        st.markdown("---")

        # ---- Full history table -------------------------------------------------
        st.markdown('<div class="section-title">📋 Prediction History</div>', unsafe_allow_html=True)
        display_cols = [
            "timestamp", "provider", "phase", "season", "predicted_kwh",
            "energy_charge_inr", "fppas_inr", "fixed_charge_inr",
            "electricity_duty_inr", "total_bill_inr"
        ]
        st.dataframe(
            df[display_cols].rename(columns={
                "timestamp":             "Timestamp",
                "provider":              "Provider",
                "phase":                 "Phase/Load",
                "season":                "Season",
                "predicted_kwh":         "kWh",
                "energy_charge_inr":     "Energy (₹)",
                "fppas_inr":             "FPPAS (₹)",
                "fixed_charge_inr":      "Fixed (₹)",
                "electricity_duty_inr":  "Duty (₹)",
                "total_bill_inr":        "Total (₹)",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")

        chart_col1, chart_col2 = st.columns(2)

        # ---- Chart 1: Total Bill Over Time --------------------------------------
        with chart_col1:
            st.markdown('<div class="section-title">📈 Total Bill Over Time</div>', unsafe_allow_html=True)
            df_sorted = df.sort_values("timestamp")
            fig_time = px.bar(
                df_sorted,
                x="timestamp",
                y="total_bill_inr",
                color="provider",
                color_discrete_map={
                    "Torrent Power": "#1565C0",
                    "UGVCL":         "#42A5F5",
                },
                labels={"timestamp": "Date", "total_bill_inr": "Total Bill (₹)", "provider": "Provider"},
                template="plotly_white",
            )
            fig_time.update_layout(
                xaxis_tickangle=-30,
                legend_title_text="Provider",
                margin=dict(t=20, b=10),
            )
            st.plotly_chart(fig_time, use_container_width=True)

        # ---- Chart 2: Slab Cost Breakdown (Latest Record) -----------------------
        with chart_col2:
            st.markdown('<div class="section-title">🧱 Cost Breakdown — Latest Record</div>', unsafe_allow_html=True)
            latest = df.iloc[0]
            breakdown_labels = ["Energy Charge", "FPPAS", "Fixed Charge", "Electricity Duty"]
            breakdown_values = [
                latest["energy_charge_inr"],
                latest["fppas_inr"],
                latest["fixed_charge_inr"],
                latest["electricity_duty_inr"],
            ]
            fig_breakdown = go.Figure(go.Bar(
                x=breakdown_labels,
                y=breakdown_values,
                marker_color=["#1565C0", "#1976D2", "#42A5F5", "#90CAF9"],
                text=[f"₹{v:,.0f}" for v in breakdown_values],
                textposition="outside",
            ))
            fig_breakdown.update_layout(
                yaxis_title="Amount (₹)",
                template="plotly_white",
                margin=dict(t=20, b=10),
            )
            st.plotly_chart(fig_breakdown, use_container_width=True)

        # ---- Chart 3: Appliance-level kWh Share (Latest Record) -----------------
        st.markdown('<div class="section-title">🍕 Appliance kWh Share — Latest Record</div>', unsafe_allow_html=True)
        WATTAGES = {"ac": 1500, "fan": 75, "fridge": 150, "geyser": 2000, "washing": 500}
        DAYS = 30
        latest_kwh = {
            "Air Conditioner": WATTAGES["ac"]      * latest["ac_hours"]      * DAYS / 1000,
            "Ceiling Fan":     WATTAGES["fan"]      * latest["fan_hours"]     * DAYS / 1000,
            f"Fridge ×{int(latest['num_fridges'])}": WATTAGES["fridge"] * 24 * DAYS / 1000 * latest["num_fridges"],
            "Geyser":          WATTAGES["geyser"]   * latest["geyser_hours"]  * DAYS / 1000,
            "Washing Machine": WATTAGES["washing"]  * latest["washing_hours"] * DAYS / 1000,
        }
        # Filter out zero-usage appliances
        latest_kwh = {k: v for k, v in latest_kwh.items() if v > 0}

        fig_pie = px.pie(
            names=list(latest_kwh.keys()),
            values=list(latest_kwh.values()),
            color_discrete_sequence=px.colors.sequential.Blues_r,
            hole=0.35,
            template="plotly_white",
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(margin=dict(t=20, b=10), showlegend=True)
        st.plotly_chart(fig_pie, use_container_width=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("""
<hr style="border:1px solid #E3F2FD; margin-top:30px;">
<p style="text-align:center; color:#90A4AE; font-size:0.82rem; margin-bottom:6px;">
    ⚡ Electricity Usage &amp; Bill Forecaster · Gujarat, India ·
    Tariff data: Torrent Power (Ahmedabad RGP) &amp; UGVCL (Urban RGPU)
</p>
""", unsafe_allow_html=True)
