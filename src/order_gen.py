"""Synthetic child-order generation.

Produces a DataFrame of simulated orders with arrival price, fill price
per algorithm (POV / TWAP / AC), and market context.

Schema
------
  order_id, date, symbol, side, qty_shares, adv_frac,
  arrival_px, vwap_est, close_px,
  fill_px_pov, fill_px_twap, fill_px_ac,
  bin_prices_json   (13-element list of mid-prices, stored as JSON string)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import (
    ADV_SHARES,
    N_ORDERS_PER_SYMBOL,
    ORDER_ADV_RANGE,
    POV_RATE,
    SEED,
    SYMBOLS,
)
from src.schedules import ac_schedule, pov_schedule, twap_schedule
from src.volume_curve import (
    N_BINS,
    VOL_PROFILE,
    algo_fill_ac,
    algo_fill_pov,
    algo_fill_twap,
    bin_volume,
    brownian_bridge_path,
)


def generate_orders(market_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Generate synthetic orders and simulate fills for all three algos.

    Parameters
    ----------
    market_df : enriched daily OHLCV (output of data.load_market_data)
    seed      : random seed

    Returns
    -------
    DataFrame with one row per (order, algo) combination.
    """
    rng = np.random.default_rng(seed)
    rows = []
    oid = 0

    for sym in SYMBOLS:
        mkt = market_df[market_df["symbol"] == sym].sort_values("date").reset_index(drop=True)
        if len(mkt) < 2:
            continue

        adv = ADV_SHARES[sym]
        # Sample N random trading days (with replacement if needed)
        n = N_ORDERS_PER_SYMBOL
        idx = rng.integers(1, len(mkt), size=n)   # skip first row (NaN ret)

        # Pre-compute AC schedule for symbol (same κ for all orders, only size scales)
        ac_w = ac_schedule(sym, n_bins=N_BINS)
        pov_w = pov_schedule(n_bins=N_BINS)
        twap_w = twap_schedule(n_bins=N_BINS)

        for i in idx:
            row = mkt.iloc[i]
            O = float(row["open"])
            C = float(row["close"])
            H = float(row["high"])
            L = float(row["low"])
            vwap = float(row["vwap_est"])
            sigma = float(row["sigma_intra"])
            vol_day = float(row["volume"])

            # Arrival price: open ± small noise (order placed at market open)
            arrival_px = O * (1 + rng.normal(0, 0.0005))

            # Order size as fraction of ADV
            adv_frac = float(rng.uniform(*ORDER_ADV_RANGE))
            qty = max(100, int(adv_frac * adv))

            side = int(rng.choice([-1, 1]))   # +1 = buy, -1 = sell

            # Simulate intraday price path (Brownian bridge)
            prices = brownian_bridge_path(O, C, sigma, rng, n_steps=N_BINS)

            # Apply mild temporary market impact to price (larger order → worse fill)
            # Simple linear impact: Δp = η * (qty / adv_bin) per bin
            volumes = VOL_PROFILE * vol_day

            # POV fill
            fill_pov, _ = algo_fill_pov(prices, volumes, qty, POV_RATE)
            # Add half-spread cost
            spread_cost = (arrival_px * 0.5e-4 * {"AAPL": 1.0, "MSFT": 1.0, "SPY": 0.5}.get(sym, 1.0))
            fill_pov += side * spread_cost

            # TWAP fill
            fill_twap, _ = algo_fill_twap(prices, qty)
            fill_twap += side * spread_cost

            # AC fill
            fill_ac, _ = algo_fill_ac(prices, volumes, qty, ac_w)
            fill_ac += side * spread_cost * 0.9  # AC slightly better spread

            rows.append({
                "order_id":    oid,
                "date":        pd.Timestamp(row["date"]),
                "symbol":      sym,
                "side":        side,
                "qty_shares":  qty,
                "adv_frac":    round(adv_frac, 5),
                "arrival_px":  round(arrival_px, 4),
                "vwap_est":    round(vwap, 4),
                "close_px":    round(C, 4),
                "fill_px_pov": round(fill_pov, 4),
                "fill_px_twap":round(fill_twap, 4),
                "fill_px_ac":  round(fill_ac, 4),
                "bin_prices":  json.dumps([round(p, 4) for p in prices.tolist()]),
            })
            oid += 1

    df = pd.DataFrame(rows)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df
