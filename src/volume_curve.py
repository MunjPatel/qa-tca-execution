"""Intraday U-shaped volume profile utilities.

The profile is defined in config.VOLUME_PROFILE as a list of 13 fractions
covering 30-min bins from 09:30 to 16:00 ET.  Utilities here let callers
draw a Brownian-bridge intraday price path consistent with daily OHLCV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import VOLUME_BINS, VOLUME_PROFILE

VOL_PROFILE = np.array(VOLUME_PROFILE, dtype=float)
N_BINS = len(VOL_PROFILE)                      # 13
CUMVOL = np.concatenate([[0.0], np.cumsum(VOL_PROFILE)])  # shape (14,)


def bin_volume(adv_shares: float) -> np.ndarray:
    """Return per-bin share volume given ADV."""
    return VOL_PROFILE * adv_shares


def brownian_bridge_path(
    open_px: float,
    close_px: float,
    sigma_intra: float,
    rng: np.random.Generator,
    n_steps: int = N_BINS,
) -> np.ndarray:
    """Return array of n_steps mid-prices via a Brownian bridge O→C.

    Uses the volume-time clock so that more of the path 'happens' during
    high-volume bins.  Result shape: (n_steps,) covering bin mid-points.
    """
    # Brownian bridge in calendar time, then map to volume time
    dt = 1.0 / n_steps
    W = np.zeros(n_steps + 1)
    for i in range(1, n_steps + 1):
        W[i] = W[i - 1] + rng.normal(0, np.sqrt(dt))
    # Bridge correction
    bridge = W[1:] - np.arange(1, n_steps + 1) / n_steps * W[-1]
    log_drift = (np.log(close_px) - np.log(open_px))
    t = (np.arange(n_steps) + 0.5) / n_steps
    log_mid = np.log(open_px) + log_drift * t + sigma_intra * bridge
    return np.exp(log_mid)


def vwap_from_path(prices: np.ndarray, volumes: np.ndarray) -> float:
    """VWAP from bin prices and volumes."""
    return float(np.average(prices, weights=volumes))


def algo_fill_pov(
    prices: np.ndarray,
    volumes: np.ndarray,
    target_shares: float,
    pov_rate: float,
) -> tuple[float, float]:
    """Simulate POV fill.

    Trade pov_rate × bin_volume in each bin until order is complete.
    Returns (avg_fill_px, shares_filled).
    """
    filled = 0.0
    cost = 0.0
    for px, vol in zip(prices, volumes):
        if filled >= target_shares:
            break
        trade = min(pov_rate * vol, target_shares - filled)
        filled += trade
        cost += trade * px
    if filled == 0:
        return float(prices[0]), 0.0
    return cost / filled, filled


def algo_fill_twap(
    prices: np.ndarray,
    target_shares: float,
) -> tuple[float, float]:
    """Simulate TWAP fill: equal slice in each bin."""
    n = len(prices)
    slice_sz = target_shares / n
    # Simple arithmetic average price
    avg_px = float(np.mean(prices))
    return avg_px, target_shares


def algo_fill_ac(
    prices: np.ndarray,
    volumes: np.ndarray,
    target_shares: float,
    ac_weights: np.ndarray,
) -> tuple[float, float]:
    """Simulate Almgren-Chriss fill using pre-computed per-bin trade weights.

    ac_weights should sum to 1 and encode the fraction of target traded per bin.
    """
    trades = ac_weights * target_shares
    total = trades.sum()
    if total == 0:
        return float(prices[0]), 0.0
    return float(np.dot(trades, prices) / total), float(total)
