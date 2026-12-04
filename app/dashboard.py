"""QA-03 TCA Execution – Streamlit Dashboard.

Launch:
  streamlit run 03_qa_tca_execution/app/dashboard.py
  (from the portfolio/projects root)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Path bootstrap ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]      # 03_qa_tca_execution/
PORTFOLIO = ROOT.parents[1]                     # projects/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PORTFOLIO))

from shared.plot_theme import COLORS, apply_plotly_theme  # noqa: E402

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Execution Quality & TCA Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    f"<style>.stApp {{ background-color: {COLORS['bg']}; color: {COLORS['text']}; }}</style>",
    unsafe_allow_html=True,
)
st.title("⚡ Execution Quality & TCA Analytics")
st.caption("BestEx-style implementation shortfall, VWAP slippage, Almgren-Chriss vs POV vs TWAP")

OUT = ROOT / "outputs"
if not (OUT / "meta.json").exists():
    st.warning("⚠️ Run `python 03_qa_tca_execution/scripts/run_mvp.py` first.")
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load():
    meta = json.loads((OUT / "meta.json").read_text())
    tca  = pd.read_csv(OUT / "tca_full.csv", parse_dates=["date"])
    summ = pd.read_csv(OUT / "tca_summary.csv")
    cost = pd.read_csv(OUT / "cost_sensitivity.csv")
    sched= pd.read_csv(OUT / "schedule_comparison.csv")
    mi   = json.loads((OUT / "market_impact_params.json").read_text())
    return meta, tca, summ, cost, sched, mi

meta, tca, summ, cost, sched, mi = load()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters")
    syms = st.multiselect("Symbol", sorted(tca["symbol"].unique()), default=sorted(tca["symbol"].unique()))
    algos = st.multiselect("Algorithm", sorted(tca["algo"].unique()), default=sorted(tca["algo"].unique()))
    sides_sel = st.multiselect("Side", ["Buy (+1)", "Sell (-1)"], default=["Buy (+1)", "Sell (-1)"])
    side_map = {"Buy (+1)": 1, "Sell (-1)": -1}
    sides_num = [side_map[s] for s in sides_sel]

tca_f = tca[(tca["symbol"].isin(syms)) & (tca["algo"].isin(algos)) & (tca["side"].isin(sides_num))]

# ── KPI Row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Mean IS (POV)",  f"{meta['mean_is_pov_bps']:+.2f} bps")
c2.metric("Mean IS (TWAP)", f"{meta['mean_is_twap_bps']:+.2f} bps")
c3.metric("Mean IS (AC)",   f"{meta['mean_is_ac_bps']:+.2f} bps")
c4.metric("Best Algo",      meta["best_algo"])
c5.metric("% Beat VWAP",    f"{meta['pct_orders_better_than_vwap']:.1f}%")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5, t6 = st.tabs([
    "📊 IS Distribution",
    "📈 Schedule Comparison",
    "🔬 Cost Sensitivity",
    "⏱ Markouts",
    "📋 Summary Table",
    "📄 Memo",
])

# ── Tab 1: IS Distribution ────────────────────────────────────────────────────
with t1:
    col1, col2 = st.columns(2)
    with col1:
        fig = px.box(
            tca_f, x="algo", y="is_bps", color="algo",
            facet_col="symbol",
            title="Implementation Shortfall by Algorithm & Symbol",
            labels={"is_bps": "IS (bps)", "algo": "Algorithm"},
            color_discrete_sequence=[COLORS["accent"], COLORS["accent2"], COLORS["warn"]],
        )
        apply_plotly_theme(fig)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.histogram(
            tca_f, x="is_bps", color="algo", barmode="overlay", nbins=50,
            opacity=0.7,
            title="IS Distribution",
            labels={"is_bps": "IS (bps)"},
            color_discrete_sequence=[COLORS["accent"], COLORS["accent2"], COLORS["warn"]],
        )
        apply_plotly_theme(fig2)
        fig2.add_vline(x=0, line_dash="dash", line_color=COLORS["muted"])
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.scatter(
        tca_f, x="adv_frac", y="is_bps", color="algo", facet_col="symbol",
        opacity=0.6,
        trendline="lowess",
        title="IS vs Order Size (% ADV)",
        labels={"adv_frac": "Order Size / ADV", "is_bps": "IS (bps)"},
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"], COLORS["warn"]],
    )
    apply_plotly_theme(fig3)
    st.plotly_chart(fig3, use_container_width=True)

# ── Tab 2: Schedule Comparison ────────────────────────────────────────────────
with t2:
    sym_sel = st.selectbox("Symbol", sorted(sched["symbol"].unique()), key="sched_sym")
    sched_sym = sched[sched["symbol"] == sym_sel]

    fig = go.Figure()
    algo_colors = {"POV": COLORS["accent"], "TWAP": COLORS["accent2"], "AC": COLORS["warn"]}
    for algo in sched_sym["algo"].unique():
        sub = sched_sym[sched_sym["algo"] == algo]
        fig.add_trace(go.Bar(
            x=sub["bin"], y=sub["trade_frac"],
            name=algo, marker_color=algo_colors.get(algo, COLORS["muted"]),
            opacity=0.85,
        ))
    # Volume profile overlay
    vol_row = sched_sym[sched_sym["algo"] == "POV"]
    fig.add_trace(go.Scatter(
        x=vol_row["bin"], y=vol_row["vol_profile"],
        mode="lines+markers", name="Mkt Vol Profile",
        line=dict(color=COLORS["danger"], dash="dot", width=2),
    ))
    apply_plotly_theme(fig)
    fig.update_layout(
        title=f"Trade Schedule vs Market Volume Profile ({sym_sel})",
        barmode="group",
        xaxis_title="Intraday Bin (30-min)",
        yaxis_title="Fraction of Order Traded",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Schedule Design Logic**
    - **TWAP**: Equal fraction per bin — minimises tracking error vs a time-weighted benchmark
    - **POV**: Proportional to market volume — constant participation rate, blends with market
    - **AC (Almgren-Chriss)**: Optimal trajectory minimising E[IS] + λ·Var[IS].
      Front-loads when risk aversion is high; back-loads when temporary impact cost dominates.
    """)

# ── Tab 3: Cost Sensitivity ───────────────────────────────────────────────────
with t3:
    fig = px.line(
        cost[cost["n_orders"] >= 3],
        x="bucket_mid", y="mean_is_bps", color="algo",
        markers=True,
        title="Market Impact: Mean IS vs Order Size",
        labels={"bucket_mid": "Order Size / ADV", "mean_is_bps": "Mean IS (bps)"},
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"], COLORS["warn"]],
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Square-Root Market Impact Model: IS ≈ α + β·√(size/ADV)")
    mi_rows = [{"Algo": algo, "α (bps)": round(v["alpha"], 3),
                "β (bps)": round(v["beta"], 3), "R²": round(v["r2"], 3)}
               for algo, v in mi.items()]
    st.dataframe(pd.DataFrame(mi_rows), use_container_width=True, hide_index=True)

# ── Tab 4: Markouts ───────────────────────────────────────────────────────────
with t4:
    mko_cols = ["markout_1d_bps", "markout_5d_bps", "markout_10d_bps", "markout_21d_bps"]
    mko_labels = ["T+1d", "T+5d", "T+10d", "T+21d"]
    mko_rows = []
    for algo in tca_f["algo"].unique():
        sub = tca_f[tca_f["algo"] == algo]
        for col, lbl in zip(mko_cols, mko_labels):
            m = sub[col].dropna().mean()
            mko_rows.append({"algo": algo, "horizon": lbl, "mean_markout_bps": m})
    mko_df = pd.DataFrame(mko_rows)

    fig = px.line(
        mko_df, x="horizon", y="mean_markout_bps", color="algo",
        markers=True,
        title="Price Impact Decay (Markout Curve)",
        labels={"horizon": "Horizon", "mean_markout_bps": "Mean Markout (bps)"},
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"], COLORS["warn"]],
    )
    apply_plotly_theme(fig)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["muted"])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Reading the markout curve:**
    - **Negative markout** at short horizons → temporary price impact that reverses (liquid market, clean execution)
    - **Positive markout** throughout → information leakage or adverse selection
    - As horizon grows, markout should converge toward the fundamental drift
    """)

    # Markout heatmap by symbol
    mko_heat = []
    for sym in tca_f["symbol"].unique():
        for algo in tca_f["algo"].unique():
            sub = tca_f[(tca_f["symbol"] == sym) & (tca_f["algo"] == algo)]
            row = {"symbol": sym, "algo": algo}
            for col, lbl in zip(mko_cols, mko_labels):
                row[lbl] = round(sub[col].dropna().mean(), 2)
            mko_heat.append(row)
    st.dataframe(pd.DataFrame(mko_heat), use_container_width=True, hide_index=True)

# ── Tab 5: Summary Table ──────────────────────────────────────────────────────
with t5:
    st.subheader("Aggregate TCA Metrics by Symbol & Algorithm")
    disp_cols = [c for c in summ.columns if any(k in c for k in
                 ["symbol", "algo", "is_bps_mean", "is_bps_median", "vwap_slip_bps_mean",
                  "realized_spread", "markout_1d", "markout_5d", "markout_21d_bps_mean"])]
    st.dataframe(
        summ[disp_cols].style.format({c: "{:.2f}" for c in disp_cols
                                       if c not in ("symbol", "algo")}),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("IS and VWAP slippage in bps. Positive = adverse execution.")

# ── Tab 6: Memo ───────────────────────────────────────────────────────────────
with t6:
    memo_path = ROOT / "outputs" / "RESEARCH_MEMO.md"
    if memo_path.exists():
        st.markdown(memo_path.read_text(encoding="utf-8"))
    else:
        st.info("Run the MVP script to generate the memo.")
