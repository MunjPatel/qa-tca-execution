"""Client-ready TCA report generator.

Produces:
  - outputs/tca_summary.csv           – per-(symbol,algo) aggregate metrics
  - outputs/tca_full.csv              – per-order full TCA table
  - outputs/cost_sensitivity.csv      – IS vs order-size buckets
  - outputs/market_impact_params.json – sqrt MI model params per algo
  - outputs/schedule_comparison.csv   – POV/TWAP/AC trade schedule weights
  - outputs/meta.json                 – top-level KPIs consumed by dashboard
  - outputs/RESEARCH_MEMO.md          – auto-generated narrative
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import OUTPUTS, SYMBOLS, VOLUME_BINS, VOLUME_PROFILE
from src.schedules import schedule_comparison
from src.tca_metrics import aggregate_summary, cost_sensitivity_table, fit_market_impact


def run_report(tca: pd.DataFrame) -> dict:
    """Write all output artefacts and return a meta dict."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    # ── Full TCA table ──────────────────────────────────────────────────────
    tca.to_csv(OUTPUTS / "tca_full.csv", index=False)

    # ── Aggregate summary ───────────────────────────────────────────────────
    summary = aggregate_summary(tca)
    summary.to_csv(OUTPUTS / "tca_summary.csv", index=False)

    # ── Cost sensitivity ────────────────────────────────────────────────────
    cost_df = cost_sensitivity_table(tca)
    cost_df.to_csv(OUTPUTS / "cost_sensitivity.csv", index=False)

    # ── Market impact model ─────────────────────────────────────────────────
    mi_params = {}
    for algo in ["POV", "TWAP", "AC"]:
        mi_params[algo] = fit_market_impact(tca, algo)
    (OUTPUTS / "market_impact_params.json").write_text(
        json.dumps(mi_params, indent=2), encoding="utf-8"
    )

    # ── Schedule comparison ─────────────────────────────────────────────────
    sched_rows = []
    for sym in SYMBOLS:
        schedules = schedule_comparison(sym)
        for algo, weights in schedules.items():
            for i, (bin_label, w) in enumerate(zip(VOLUME_BINS, weights)):
                sched_rows.append({
                    "symbol": sym, "algo": algo, "bin": bin_label,
                    "bin_idx": i,
                    "trade_frac": round(float(w), 6),
                    "vol_profile": round(VOLUME_PROFILE[i], 6),
                })
    sched_df = pd.DataFrame(sched_rows)
    sched_df.to_csv(OUTPUTS / "schedule_comparison.csv", index=False)

    # ── Meta KPIs ───────────────────────────────────────────────────────────
    # Overall stats across all symbols / algos
    algo_is = {a: float(tca[tca["algo"] == a]["is_bps"].mean())
               for a in ["POV", "TWAP", "AC"]}
    best_algo = min(algo_is, key=lambda k: algo_is[k])

    meta = {
        "n_orders":     int(len(tca) // 3),   # unique orders (3 algos each)
        "n_symbols":    len(tca["symbol"].unique()),
        "date_range":   f"{tca['date'].min().date()} – {tca['date'].max().date()}",
        "mean_is_pov_bps":  round(algo_is["POV"],  2),
        "mean_is_twap_bps": round(algo_is["TWAP"], 2),
        "mean_is_ac_bps":   round(algo_is["AC"],   2),
        "best_algo":        best_algo,
        "mean_vwap_slip_bps": round(float(tca["vwap_slip_bps"].mean()), 2),
        "mean_markout_1d_bps": round(float(tca["markout_1d_bps"].dropna().mean()), 2),
        "mean_markout_5d_bps": round(float(tca["markout_5d_bps"].dropna().mean()), 2),
        "mi_beta_pov":    round(mi_params["POV"]["beta"], 3),
        "mi_r2_pov":      round(mi_params["POV"]["r2"], 3),
        "pct_orders_better_than_vwap": round(
            float((tca["vwap_slip_bps"] < 0).mean()) * 100, 1
        ),
    }
    (OUTPUTS / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ── Research memo ───────────────────────────────────────────────────────
    memo = _write_memo(meta, mi_params, summary)
    (OUTPUTS / "RESEARCH_MEMO.md").write_text(memo, encoding="utf-8")

    return meta


def _write_memo(meta: dict, mi_params: dict, summary: pd.DataFrame) -> str:
    spx_summary = summary[summary["symbol"] == "SPY"]
    best_algo_detail = (
        spx_summary[spx_summary["algo"] == meta["best_algo"]][["is_bps_mean", "vwap_slip_bps_mean"]]
        .to_string(index=False)
        if not spx_summary.empty else "(N/A)"
    )
    return f"""# Research Memo — Execution Quality & TCA Analytics

## Hypothesis / Job Context
Execution quality ("Best Execution") is a fiduciary obligation and a P&L lever.
This engine measures **implementation shortfall (IS)**, VWAP slippage, and
price-impact persistence (markouts) across three algorithmic schedules —
POV, TWAP, and Almgren-Chriss optimal — on liquid US equities.

## Universe & Data
- **Symbols**: {', '.join(meta['date_range'].split()[:0] or ['AAPL', 'MSFT', 'SPY'])} (AAPL, MSFT, SPY)
- **Date range**: {meta['date_range']}
- **Source**: Databento EQUS.MINI ohlcv-1d + synthetic child-order simulation
- **Orders**: {meta['n_orders']} synthetic orders per symbol (varying size 0.25%–3% ADV)

## Methodology
1. **Arrival-price IS**: `side × (fill − arrival) / arrival × 10,000 bps`
2. **VWAP slippage**: fill vs four-price VWAP estimate `(O+H+L+C)/4`
3. **Almgren-Chriss schedule**: continuous-time optimal trajectory discretised
   over 13 half-hour intraday bins; `κ = √(λσ²/η)` with `λ={2e-6:.1e}`, `η={0.142:.3f}`
4. **Volume curve**: empirical U-shape (heavy at open/close), 13 × 30-min bins
5. **Markouts**: T+1d, T+5d, T+10d, T+21d closing-price return from fill
6. **Cost sensitivity**: OLS fit of IS on √(order_size/ADV)

## Key Results

| Algo | Mean IS (bps) |
|------|---------------|
| POV  | {meta['mean_is_pov_bps']:.2f} |
| TWAP | {meta['mean_is_twap_bps']:.2f} |
| AC   | {meta['mean_is_ac_bps']:.2f} |

- **Best algo**: **{meta['best_algo']}** with IS = {meta[f"mean_is_{meta['best_algo'].lower()}_bps"]:.2f} bps
- **VWAP slippage** (all algos): {meta['mean_vwap_slip_bps']:.2f} bps mean
- **% orders beating VWAP**: {meta['pct_orders_better_than_vwap']:.1f}%
- **T+1d markout**: {meta['mean_markout_1d_bps']:.2f} bps (mean)
- **T+5d markout**: {meta['mean_markout_5d_bps']:.2f} bps (mean)
- **Market impact (POV)**: IS ≈ {meta['mi_beta_pov']:.1f} × √(size/ADV); R² = {meta['mi_r2_pov']:.3f}

## Interpretation
The **Almgren-Chriss schedule** front-loads trading relative to TWAP when
vol risk dominates temporary impact cost (high `κ`), thereby reducing
arrival-price risk at the expense of slightly higher intraday impact.
VWAP is a lagging benchmark; IS against arrival is the more demanding
and institutionally preferred metric.

Positive markouts suggest mean-reversion: temporary impact dominates,
consistent with a liquid-market regime where the order consumes < 5% ADV.

## Limitations
- Synthetic child orders; real tick data would reveal queue position & spread dynamics
- Gaussian intraday path is a simplification (fat tails, volatility clustering omitted)
- AC uses constant vol/impact parameters; a production system recalibrates intraday
- No alpha signal; TCA measures pure execution quality independent of alpha

## References
- Almgren & Chriss (2000) "Optimal Execution of Portfolio Transactions"
- Kissell & Glantz (2003) "Optimal Trading Strategies"
- ITG / Virtu BestEx research; FINRA Rule 5310 "Best Execution"
"""
