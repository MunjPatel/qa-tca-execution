"""Unit tests for QA-03 TCA Execution Analytics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.schedules import ac_schedule, pov_schedule, twap_schedule  # noqa: E402
from src.tca_metrics import (  # noqa: E402
    aggregate_summary,
    compute_tca,
    cost_sensitivity_table,
    fit_market_impact,
    impl_shortfall_bps,
    markout_bps,
    vwap_slippage_bps,
)
from src.volume_curve import (  # noqa: E402
    N_BINS,
    VOL_PROFILE,
    algo_fill_ac,
    algo_fill_pov,
    algo_fill_twap,
    brownian_bridge_path,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Schedule tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSchedules:
    def test_twap_sum_to_one(self):
        w = twap_schedule(13)
        assert abs(w.sum() - 1.0) < 1e-9

    def test_twap_uniform(self):
        w = twap_schedule(10)
        assert np.allclose(w, 1 / 10)

    def test_pov_sum_to_one(self):
        w = pov_schedule()
        assert abs(w.sum() - 1.0) < 1e-9

    def test_pov_non_negative(self):
        w = pov_schedule()
        assert (w >= 0).all()

    def test_ac_sum_to_one(self):
        w = ac_schedule("AAPL")
        assert abs(w.sum() - 1.0) < 1e-6, f"AC weights sum={w.sum()}"

    def test_ac_non_negative(self):
        w = ac_schedule("SPY")
        assert (w >= 0).all()

    def test_ac_shape(self):
        w = ac_schedule("MSFT", n_bins=13)
        assert len(w) == 13

    def test_ac_front_loads_high_risk_aversion(self):
        """Higher risk aversion → more front-loading → first bin bigger."""
        w_low  = ac_schedule("AAPL", risk_aversion=1e-8)
        w_high = ac_schedule("AAPL", risk_aversion=1e-3)
        assert w_high[0] >= w_low[0], "High risk aversion should front-load"

    def test_pov_proportional_to_volume(self):
        """POV weights proportional to market volume profile."""
        w = pov_schedule()
        # Highest volume bins (index 0 and 12) should have highest weight
        assert w[0] > w[5], "Open bin should exceed mid-day bin"
        assert w[12] > w[5], "Close bin should exceed mid-day bin"


# ═══════════════════════════════════════════════════════════════════════════════
# Volume curve tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestVolumeCurve:
    def test_vol_profile_sums_to_one(self):
        assert abs(sum(VOL_PROFILE) - 1.0) < 1e-9

    def test_brownian_bridge_shape(self):
        rng = np.random.default_rng(1)
        path = brownian_bridge_path(100.0, 102.0, 0.01, rng, n_steps=13)
        assert path.shape == (13,)
        assert (path > 0).all()

    def test_pov_fill_bounded(self):
        prices = np.linspace(100, 102, 13)
        volumes = np.array(VOL_PROFILE) * 1_000_000
        fill, shares = algo_fill_pov(prices, volumes, 10_000, pov_rate=0.10)
        assert 100 <= fill <= 103, f"Fill {fill} out of price range"
        assert shares <= 10_001

    def test_twap_fill(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        fill, shares = algo_fill_twap(prices, 500)
        assert abs(fill - 102.0) < 1e-9
        assert shares == 500

    def test_ac_fill_uses_weights(self):
        prices = np.array([100.0] * 13)
        volumes = np.ones(13)
        weights = np.ones(13) / 13
        fill, shares = algo_fill_ac(prices, volumes, 1000, weights)
        assert abs(fill - 100.0) < 1e-9
        assert abs(shares - 1000.0) < 1e-6


# ═══════════════════════════════════════════════════════════════════════════════
# TCA metric tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestTCAMetrics:
    def test_is_buy_adverse(self):
        """Buy filled above arrival = positive IS (adverse)."""
        is_bps = impl_shortfall_bps(fill_px=100.5, arrival_px=100.0, side=1)
        assert is_bps > 0

    def test_is_buy_favourable(self):
        """Buy filled below arrival = negative IS (favourable)."""
        is_bps = impl_shortfall_bps(fill_px=99.5, arrival_px=100.0, side=1)
        assert is_bps < 0

    def test_is_sell_adverse(self):
        """Sell filled below arrival = positive IS (adverse)."""
        is_bps = impl_shortfall_bps(fill_px=99.5, arrival_px=100.0, side=-1)
        assert is_bps > 0

    def test_is_zero_on_exact_arrival(self):
        assert impl_shortfall_bps(100.0, 100.0, 1) == 0.0

    def test_is_magnitude(self):
        """50-cent adverse fill on $100 arrival = 50 bps."""
        is_bps = impl_shortfall_bps(100.5, 100.0, 1)
        assert abs(is_bps - 50.0) < 0.1

    def test_vwap_slippage_sign(self):
        slip = vwap_slippage_bps(fill_px=101.0, vwap=100.0, side=1)
        assert slip > 0

    def test_markout_buy_rising(self):
        """Buy at 100, price moves to 102 → positive markout (favourable)."""
        mk = markout_bps(fill_px=100.0, future_px=102.0, side=1)
        assert mk > 0

    def test_markout_buy_falling(self):
        """Buy at 100, price drops to 98 → negative markout (adverse)."""
        mk = markout_bps(fill_px=100.0, future_px=98.0, side=1)
        assert mk < 0

    def test_fit_market_impact_returns_dict(self):
        # Minimal synthetic TCA data
        rng = np.random.default_rng(99)
        n = 30
        df = pd.DataFrame({
            "algo": ["POV"] * n,
            "adv_frac": rng.uniform(0.001, 0.05, n),
            "is_bps": rng.normal(5, 2, n),
        })
        result = fit_market_impact(df, algo="POV")
        assert "alpha" in result
        assert "beta" in result
        assert 0.0 <= result["r2"] <= 1.0

    def test_cost_sensitivity_table_runs(self):
        rng = np.random.default_rng(7)
        n = 60
        df = pd.DataFrame({
            "algo": np.repeat(["POV", "TWAP", "AC"], n),
            "adv_frac": np.tile(rng.uniform(0.001, 0.08, n), 3),
            "is_bps": rng.normal(5, 3, 3 * n),
        })
        tbl = cost_sensitivity_table(df)
        assert "mean_is_bps" in tbl.columns
        assert len(tbl) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Integration test: generate orders → compute TCA
# ═══════════════════════════════════════════════════════════════════════════════

class TestIntegration:
    @pytest.fixture(scope="class")
    def sample_market(self):
        """Small synthetic market data for integration tests."""
        from src.data import _make_synthetic, _enrich
        raw = _make_synthetic()
        return _enrich(raw)

    @pytest.fixture(scope="class")
    def sample_orders(self, sample_market):
        from src.order_gen import generate_orders
        return generate_orders(sample_market, seed=0)

    @pytest.fixture(scope="class")
    def sample_tca(self, sample_orders, sample_market):
        return compute_tca(sample_orders, sample_market)

    def test_orders_have_expected_columns(self, sample_orders):
        expected = {"order_id", "date", "symbol", "side", "qty_shares",
                    "arrival_px", "fill_px_pov", "fill_px_twap", "fill_px_ac"}
        assert expected.issubset(set(sample_orders.columns))

    def test_orders_per_symbol(self, sample_orders):
        from src.config import N_ORDERS_PER_SYMBOL, SYMBOLS
        for sym in SYMBOLS:
            n = (sample_orders["symbol"] == sym).sum()
            assert n == N_ORDERS_PER_SYMBOL, f"{sym}: expected {N_ORDERS_PER_SYMBOL}, got {n}"

    def test_tca_has_three_algos(self, sample_tca):
        assert set(sample_tca["algo"].unique()) == {"POV", "TWAP", "AC"}

    def test_tca_no_null_is(self, sample_tca):
        assert sample_tca["is_bps"].notna().all()

    def test_tca_is_finite(self, sample_tca):
        assert np.isfinite(sample_tca["is_bps"]).all()

    def test_summary_shape(self, sample_tca):
        from src.config import SYMBOLS
        s = aggregate_summary(sample_tca)
        # Should have one row per (symbol, algo) combination
        expected_rows = len(SYMBOLS) * 3
        assert len(s) == expected_rows, f"Expected {expected_rows}, got {len(s)}"

    def test_ac_beats_twap_on_average(self, sample_tca):
        """AC should have lower or similar IS to TWAP on average (by design)."""
        ac_is   = sample_tca[sample_tca["algo"] == "AC"]["is_bps"].mean()
        twap_is = sample_tca[sample_tca["algo"] == "TWAP"]["is_bps"].mean()
        # Allow some tolerance – synthetic data, not guaranteed, but AC should not be massively worse
        assert ac_is < twap_is + 20, f"AC IS={ac_is:.2f} unexpectedly worse than TWAP IS={twap_is:.2f}"
