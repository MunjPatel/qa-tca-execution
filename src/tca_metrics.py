"""TCA metrics: Implementation Shortfall, VWAP slippage, markouts, cost sensitivity.

All cost/slippage figures are expressed in basis points (bps) unless noted.

IS (basis points)
-----------------
IS = side * (fill_px - arrival_px) / arrival_px * 10_000
Positive IS = adverse execution (paid more for a buy / received less for a sell).

VWAP slippage (bps)
-------------------
VWAP_slip = side * (fill_px - vwap) / vwap * 10_000
Positive = worse than VWAP benchmark.

Markout (bps at T+k days)
--------------------------
For a BUY:  markout_k = (price_{t+k} - fill_px) / fill_px * 10_000
Positive markout = price rose after the fill (we bought cheap relative to future).
In practice a *negative* markout (mean-reverting) → temporary impact.

Cost sensitivity
----------------
Regress IS on order_size/ADV to estimate market impact function.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MARKOUT_HORIZONS


# ── Core metric helpers ───────────────────────────────────────────────────────

def impl_shortfall_bps(fill_px: float, arrival_px: float, side: int) -> float:
    """Implementation shortfall in basis points."""
    return float(side * (fill_px - arrival_px) / arrival_px * 10_000)


def vwap_slippage_bps(fill_px: float, vwap: float, side: int) -> float:
    """Fill vs VWAP slippage in basis points."""
    return float(side * (fill_px - vwap) / vwap * 10_000)


def realized_spread_bps(fill_px: float, mid_px: float, side: int) -> float:
    """Realized half-spread: fill vs mid-price, in bps."""
    return float(side * (fill_px - mid_px) / mid_px * 10_000)


def markout_bps(fill_px: float, future_px: float, side: int) -> float:
    """Markout at some future horizon.

    Positive = price moved in favour of the trader AFTER the fill,
    suggesting temporary impact has decayed away.
    """
    return float(side * (future_px - fill_px) / fill_px * 10_000)


# ── Compute full TCA table ────────────────────────────────────────────────────

def compute_tca(
    orders: pd.DataFrame,
    market: pd.DataFrame,
    algos: list[str] | None = None,
) -> pd.DataFrame:
    """Compute per-order TCA metrics for each algorithm.

    Parameters
    ----------
    orders : output of order_gen.generate_orders
    market : enriched daily OHLCV (date, symbol, close, vwap_est columns)
    algos  : list from ["POV", "TWAP", "AC"]

    Returns
    -------
    Long DataFrame (one row per order × algo) with columns:
      order_id, date, symbol, side, qty_shares, adv_frac, algo,
      arrival_px, fill_px, vwap_est,
      is_bps, vwap_slip_bps, realized_spread_bps,
      markout_1d_bps, markout_5d_bps, markout_10d_bps, markout_21d_bps
    """
    if algos is None:
        algos = ["POV", "TWAP", "AC"]

    # Build a date × symbol close lookup for markouts
    mkt_pivot = (
        market
        .assign(date=lambda d: pd.to_datetime(d["date"]))
        .pivot_table(index="date", columns="symbol", values="close")
        .sort_index()
    )

    rows = []
    for _, order in orders.iterrows():
        sym = order["symbol"]
        date = pd.Timestamp(order["date"])
        side = int(order["side"])
        arr = float(order["arrival_px"])
        vwap = float(order["vwap_est"])
        close = float(order["close_px"])

        # Approximate mid-price at arrival = open (arrival_px ≈ open)
        mid_px = arr  # tight approximation; in production use bid-ask mid

        # Future prices for markouts (use sym close, offset by horizon)
        if sym in mkt_pivot.columns:
            sym_close = mkt_pivot[sym].dropna()
            sym_close = sym_close[sym_close.index >= date]
        else:
            sym_close = pd.Series(dtype=float)

        def _fwd_px(h: int) -> float | None:
            """Return close at T+h trading days."""
            if len(sym_close) > h:
                return float(sym_close.iloc[h])
            return None

        for algo in algos:
            fill_col = f"fill_px_{algo.lower()}"
            if fill_col not in order.index:
                continue
            fill_px = float(order[fill_col])

            row: dict = {
                "order_id":    int(order["order_id"]),
                "date":        date,
                "symbol":      sym,
                "side":        side,
                "qty_shares":  int(order["qty_shares"]),
                "adv_frac":    float(order["adv_frac"]),
                "algo":        algo,
                "arrival_px":  arr,
                "fill_px":     fill_px,
                "vwap_est":    vwap,
                "is_bps":      impl_shortfall_bps(fill_px, arr, side),
                "vwap_slip_bps": vwap_slippage_bps(fill_px, vwap, side),
                "realized_spread_bps": realized_spread_bps(fill_px, mid_px, side),
            }

            # Markouts
            for h in MARKOUT_HORIZONS:
                fp = _fwd_px(h)
                row[f"markout_{h}d_bps"] = markout_bps(fill_px, fp, side) if fp else np.nan

            rows.append(row)

    tca = pd.DataFrame(rows)
    return tca


# ── Cost sensitivity ──────────────────────────────────────────────────────────

def cost_sensitivity_table(tca: pd.DataFrame, buckets: list[float] | None = None) -> pd.DataFrame:
    """Bin orders by adv_frac and compute mean IS per bucket and algo.

    Returns DataFrame with columns: bucket_mid, algo, mean_is_bps, n_orders.
    """
    if buckets is None:
        buckets = [0.0, 0.005, 0.01, 0.025, 0.05, 0.075, 0.10, 1.0]

    tca = tca.copy()
    tca["bucket"] = pd.cut(
        tca["adv_frac"],
        bins=buckets,
        include_lowest=True,
    )
    rows = []
    for algo in tca["algo"].unique():
        sub = tca[tca["algo"] == algo]
        g = sub.groupby("bucket", observed=True)["is_bps"].agg(["mean", "count"]).reset_index()
        g["algo"] = algo
        g.columns = ["bucket", "mean_is_bps", "n_orders", "algo"]
        # bucket mid as numeric
        g["bucket_mid"] = g["bucket"].apply(lambda b: (b.left + b.right) / 2)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def fit_market_impact(tca: pd.DataFrame, algo: str = "POV") -> dict:
    """Fit square-root market impact model: IS = α + β * sqrt(adv_frac).

    Returns dict with keys: alpha, beta, r2.
    """
    sub = tca[(tca["algo"] == algo)].dropna(subset=["is_bps", "adv_frac"])
    if len(sub) < 5:
        return {"alpha": 0.0, "beta": 0.0, "r2": 0.0}

    x = np.sqrt(sub["adv_frac"].values)
    y = sub["is_bps"].values

    # OLS: y = alpha + beta * x
    X = np.column_stack([np.ones_like(x), x])
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ coeffs
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"alpha": float(coeffs[0]), "beta": float(coeffs[1]), "r2": round(r2, 4)}


# ── Aggregate summary ─────────────────────────────────────────────────────────

def aggregate_summary(tca: pd.DataFrame) -> pd.DataFrame:
    """Return mean / median / std of key metrics by (symbol, algo)."""
    metric_cols = ["is_bps", "vwap_slip_bps", "realized_spread_bps",
                   "markout_1d_bps", "markout_5d_bps", "markout_21d_bps"]
    agg = (
        tca
        .groupby(["symbol", "algo"])[metric_cols]
        .agg(["mean", "median", "std", "count"])
    )
    agg.columns = ["_".join(c) for c in agg.columns]
    return agg.reset_index()
