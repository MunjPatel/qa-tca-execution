"""Data loading: Databento EQUS.MINI daily OHLCV with synthetic fallback.

Returns a DataFrame with columns:
    date, symbol, open, high, low, close, volume, vwap_est, ret, sigma_intra
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ADV_SHARES,
    ANNUAL_VOL,
    APPROX_PRICE,
    DATA_CACHE,
    DATA_END,
    DATA_START,
    DATABENTO_DATASET,
    SYMBOLS,
)

CACHE_PATH = DATA_CACHE / "equs_mini_ohlcv_daily.parquet"


def _fetch_databento() -> pd.DataFrame:
    """Try to pull daily OHLCV from Databento EQUS.MINI."""
    import databento as db  # type: ignore

    api_key = os.getenv("DATABENTO_API_KEY", "")
    if not api_key:
        raise EnvironmentError("DATABENTO_API_KEY not set")

    client = db.Historical(key=api_key)
    store = client.timeseries.get_range(
        dataset=DATABENTO_DATASET,
        schema="ohlcv-1d",
        symbols=SYMBOLS,
        start=DATA_START,
        end=DATA_END,
        stype_in="raw_symbol",
    )
    df = store.to_df()
    # Databento returns a DataFrame with ts_event as index and 'symbol' as a column.
    # Reset index to bring ts_event into columns, then deduplicate.
    df = df.reset_index()

    # Deduplicate columns (keep first occurrence)
    seen: set = set()
    new_cols = []
    for c in df.columns:
        if c in seen:
            new_cols.append(f"_dup_{c}")
        else:
            seen.add(c)
            new_cols.append(c)
    df.columns = new_cols
    # Drop any _dup_ columns
    df = df[[c for c in df.columns if not c.startswith("_dup_")]]

    # Normalise column names
    rename = {}
    for col in df.columns:
        lc = col.lower()
        if lc in ("ts_event", "ts_recv", "time", "timestamp"):
            rename[col] = "date"
        elif lc in ("open", "open_px"):
            rename[col] = "open"
        elif lc in ("high", "high_px"):
            rename[col] = "high"
        elif lc in ("low", "low_px"):
            rename[col] = "low"
        elif lc in ("close", "close_px"):
            rename[col] = "close"
        elif lc in ("volume", "size"):
            rename[col] = "volume"
    df = df.rename(columns=rename)

    # Ensure symbol column present
    sym_col = next((c for c in df.columns if c.lower() in ("symbol", "ticker")), None)
    if sym_col and sym_col != "symbol":
        df = df.rename(columns={sym_col: "symbol"})

    # Date normalisation
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    # price scale: Databento OHLCV prices are in fixed-point int64 (divide by 1e9)
    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            med = df[col].dropna().median()
            if med > 1_000_000:
                df[col] = df[col] / 1e9

    # Keep only required columns (drop missing)
    keep = [c for c in ["date", "symbol", "open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep].dropna(subset=["date", "open", "close"])

    # Filter to requested symbols only
    if "symbol" in df.columns:
        df = df[df["symbol"].isin(SYMBOLS)]

    return df.reset_index(drop=True)


def _make_synthetic() -> pd.DataFrame:
    """Generate realistic synthetic daily OHLCV using GBM for AAPL, MSFT, SPY."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(DATA_START, DATA_END)
    rows = []
    for sym in SYMBOLS:
        S0 = APPROX_PRICE[sym]
        sigma_ann = ANNUAL_VOL[sym]
        sigma_day = sigma_ann / np.sqrt(252)
        adv = ADV_SHARES[sym]
        S = S0
        for d in dates:
            ret = rng.normal(0.0003, sigma_day)  # slight positive drift
            O = S * np.exp(rng.normal(0, 0.002))  # gap at open
            C = O * np.exp(ret)
            H = max(O, C) * np.exp(abs(rng.normal(0, 0.004)))
            L = min(O, C) * np.exp(-abs(rng.normal(0, 0.004)))
            vol = int(adv * np.exp(rng.normal(0, 0.3)))
            rows.append(dict(date=d, symbol=sym, open=round(O, 4),
                             high=round(H, 4), low=round(L, 4),
                             close=round(C, 4), volume=vol))
            S = C
    return pd.DataFrame(rows)


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns: vwap_est, daily log-return, intraday vol proxy."""
    df = df.copy()
    # Four-price VWAP approximation
    df["vwap_est"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    # Parkinson intraday vol (σ per day)
    df["sigma_intra"] = (df["high"] / df["low"]).apply(np.log) / (2 * np.sqrt(2 * np.log(2)))
    df["ret"] = df.groupby("symbol")["close"].transform(lambda x: x.pct_change())
    df = df.dropna(subset=["ret"]).reset_index(drop=True)
    return df


def load_market_data(force_refresh: bool = False) -> pd.DataFrame:
    """Return enriched daily OHLCV DataFrame (from cache, Databento, or synthetic)."""
    DATA_CACHE.mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists() and not force_refresh:
        print(f"  [data] Loading from cache: {CACHE_PATH.name}")
        df = pd.read_parquet(CACHE_PATH)
        return _enrich(df)

    # Try Databento first
    try:
        print("  [data] Fetching from Databento …")
        df = _fetch_databento()
        print(f"  [data] Databento OK – {len(df):,} rows")
    except Exception as exc:
        print(f"  [data] Databento unavailable ({exc}); using synthetic data")
        df = _make_synthetic()
        print(f"  [data] Synthetic data generated – {len(df):,} rows")

    df.to_parquet(CACHE_PATH, index=False)
    return _enrich(df)
