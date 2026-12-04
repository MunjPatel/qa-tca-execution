"""Configuration for QA-03 TCA Execution Analytics."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = ROOT / "data" / "cache"
OUTPUTS = ROOT / "outputs"

# ── Market universe ──────────────────────────────────────────────────────────
SYMBOLS = ["AAPL", "MSFT", "SPY"]
DATABENTO_DATASET = "EQUS.MINI"
DATA_START = "2023-03-28"   # EQUS.MINI earliest available date
DATA_END = "2024-12-31"

# ── Instrument characteristics (approximate, used for synthetic simulation) ──
TYPICAL_SPREAD_BPS: dict[str, float] = {
    "AAPL": 1.0,
    "MSFT": 1.0,
    "SPY":  0.5,
}
ADV_SHARES: dict[str, float] = {         # average daily volume (shares)
    "AAPL": 60_000_000,
    "MSFT": 25_000_000,
    "SPY":  80_000_000,
}
APPROX_PRICE: dict[str, float] = {       # used only for synthetic data
    "AAPL": 180.0,
    "MSFT": 380.0,
    "SPY":  460.0,
}
ANNUAL_VOL: dict[str, float] = {         # annualised vol, used in AC calibration
    "AAPL": 0.25,
    "MSFT": 0.22,
    "SPY":  0.15,
}

# ── Intraday volume curve (13 × 30-min bins, 09:30–16:00 ET) ─────────────────
# Classic U-shape: heavy at open, lighter mid-day, picks up at close
VOLUME_BINS = [
    "09:30", "10:00", "10:30", "11:00", "11:30",
    "12:00", "12:30", "13:00", "13:30", "14:00",
    "14:30", "15:00", "15:30",
]
# Fraction of ADV in each bin (must sum to 1)
VOLUME_PROFILE = [
    0.138, 0.095, 0.072, 0.060, 0.055,
    0.052, 0.050, 0.055, 0.060, 0.065,
    0.075, 0.095, 0.128,
]
assert abs(sum(VOLUME_PROFILE) - 1.0) < 1e-9

# ── Order generation ─────────────────────────────────────────────────────────
N_ORDERS_PER_SYMBOL = 60       # synthetic orders per symbol over the sample
ORDER_ADV_RANGE = (0.0025, 0.03)  # order size as fraction of ADV
SEED = 42

# ── Algorithm parameters ─────────────────────────────────────────────────────
POV_RATE = 0.08                 # 8 % participation-of-volume
TWAP_SLICES = 13                # one per half-hour bin
# Almgren-Chriss: κ = sqrt(λσ²/η)
AC_RISK_AVERSION = 2e-6         # λ  ($/share² per share traded)
AC_TEMP_IMPACT_ETA = 0.142      # η  ($ impact per share/min), Kyle-lambda style
AC_N_SLICES = 13                # discretise horizon to 13 intervals

# ── Markout horizons (in trading-day multiples) ───────────────────────────────
MARKOUT_HORIZONS = [1, 5, 10, 21]   # T+1d, T+1w, T+2w, T+1m

# ── Cost sensitivity buckets (order size / ADV) ──────────────────────────────
COST_BUCKETS = [0.001, 0.005, 0.01, 0.025, 0.05, 0.10]
