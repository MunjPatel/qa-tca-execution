"""Execution schedule generators: POV, TWAP, Almgren-Chriss.

Each function returns a np.ndarray of per-bin trade fractions (sums to 1).
"""
from __future__ import annotations

import numpy as np

from src.config import (
    AC_N_SLICES,
    AC_RISK_AVERSION,
    AC_TEMP_IMPACT_ETA,
    ANNUAL_VOL,
    POV_RATE,
    TWAP_SLICES,
    VOLUME_PROFILE,
)

VOL_PROFILE = np.array(VOLUME_PROFILE, dtype=float)
N_BINS = len(VOL_PROFILE)


def pov_schedule(
    pov_rate: float = POV_RATE,
    n_bins: int = N_BINS,
    vol_profile: np.ndarray | None = None,
) -> np.ndarray:
    """Trade pov_rate fraction of each bin's volume.

    Returns per-bin weights proportional to the volume profile,
    truncated/normalised to sum to 1.
    """
    if vol_profile is None:
        vol_profile = VOL_PROFILE
    raw = pov_rate * vol_profile
    raw = raw / raw.sum()          # normalise so weights sum to 1
    return raw


def twap_schedule(n_bins: int = N_BINS) -> np.ndarray:
    """Equal fraction in every bin."""
    return np.ones(n_bins, dtype=float) / n_bins


def ac_schedule(
    symbol: str,
    n_bins: int = AC_N_SLICES,
    risk_aversion: float = AC_RISK_AVERSION,
    eta: float = AC_TEMP_IMPACT_ETA,
    sigma_annual: float | None = None,
) -> np.ndarray:
    """Almgren-Chriss optimal execution schedule.

    Discretises the continuous-time AC trajectory over n_bins intervals.

    Returns per-bin trade-fraction array (sums to 1).

    Theory
    ------
    Optimal holdings: x(t) = X * sinh(κ(T-t)) / sinh(κT)
    where κ = sqrt(λ σ² / η), T = horizon (1 trading day),
    σ = intraday vol (daily), λ = risk aversion, η = temp impact.

    Front-loading increases when risk aversion λ is high or vol σ is high
    (the trader fears adverse drift).  Back-loading when market impact η
    dominates.
    """
    if sigma_annual is None:
        sigma_annual = ANNUAL_VOL.get(symbol, 0.20)

    sigma_day = sigma_annual / np.sqrt(252)      # daily vol
    kappa = np.sqrt(risk_aversion * sigma_day**2 / eta)

    tau = 1.0 / n_bins                          # fraction of day per bin
    j = np.arange(n_bins + 1, dtype=float)
    # Avoid sinh overflow for large kappa*T
    kT = kappa * n_bins * tau                   # = kappa (since T = 1 day)
    if kT > 100:
        # Heavy risk aversion → liquidate all in first bin
        weights = np.zeros(n_bins)
        weights[0] = 1.0
        return weights

    holdings = np.sinh(kappa * (n_bins - j) * tau) / np.sinh(kappa * n_bins * tau)
    trades = holdings[:-1] - holdings[1:]       # positive = buy
    if trades.sum() <= 0:
        return twap_schedule(n_bins)
    trades = np.clip(trades, 0, None)
    return trades / trades.sum()


def schedule_comparison(
    symbol: str,
    n_bins: int = N_BINS,
    **ac_kwargs,
) -> dict[str, np.ndarray]:
    """Return all three schedule arrays for comparison."""
    return {
        "POV":  pov_schedule(n_bins=n_bins),
        "TWAP": twap_schedule(n_bins),
        "AC":   ac_schedule(symbol, n_bins=n_bins, **ac_kwargs),
    }
