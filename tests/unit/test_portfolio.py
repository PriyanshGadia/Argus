"""Unit tests for argus_portfolio: HRP, NCO, and Fractional Kelly Sizing."""

import numpy as np
import pandas as pd
import pytest
from argus_portfolio.hrp_nco import (
    correlation_distance,
    hierarchical_risk_parity,
)
from argus_portfolio.kelly import (
    compute_kelly_fraction,
    compute_meta_gated_kelly,
)


@pytest.fixture
def sample_returns_matrix() -> pd.DataFrame:
    """Generate synthetic correlated asset returns for 5 assets."""
    np.random.seed(42)
    n_days = 250
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")

    # Correlated factors
    mkt = np.random.normal(0.0004, 0.01, size=n_days)
    ind = np.random.normal(0.0002, 0.012, size=n_days)

    r1 = 0.8 * mkt + 0.5 * ind + np.random.normal(0, 0.005, size=n_days)
    r2 = 0.7 * mkt + 0.6 * ind + np.random.normal(0, 0.005, size=n_days)
    r3 = 0.2 * mkt - 0.4 * ind + np.random.normal(0, 0.01, size=n_days)
    r4 = 0.1 * mkt + 0.1 * ind + np.random.normal(0, 0.015, size=n_days)
    r5 = 0.9 * mkt + 0.1 * ind + np.random.normal(0, 0.008, size=n_days)

    df = pd.DataFrame(
        {"ASSET_1": r1, "ASSET_2": r2, "ASSET_3": r3, "ASSET_4": r4, "ASSET_5": r5},
        index=dates,
    )
    return df


class TestHRP:
    """Tests for Hierarchical Risk Parity."""

    def test_correlation_distance(self) -> None:
        """Distance between perfectly correlated assets should be 0, uncorrelated sqrt(0.5)."""
        corr = np.array([[1.0, 1.0], [1.0, 1.0]])
        dist = correlation_distance(corr)
        assert np.isclose(dist[0, 1], 0.0)

        uncorr = np.array([[1.0, 0.0], [0.0, 1.0]])
        dist_uncorr = correlation_distance(uncorr)
        assert np.isclose(dist_uncorr[0, 1], np.sqrt(0.5))

    def test_hrp_weights_sum_to_one(self, sample_returns_matrix: pd.DataFrame) -> None:
        """HRP portfolio weights must sum to 1.0 and all be positive (long-only)."""
        res = hierarchical_risk_parity(sample_returns_matrix, linkage_method="ward")
        assert np.isclose(res.weights.sum(), 1.0)
        assert (res.weights >= 0.0).all()
        assert len(res.weights) == 5

    def test_hrp_diversification(self, sample_returns_matrix: pd.DataFrame) -> None:
        """HRP should allocate positive weights across all uncorrelated clusters."""
        res = hierarchical_risk_parity(sample_returns_matrix, linkage_method="ward")
        # No single asset should receive 100% weight in a diversified universe
        assert (res.weights < 0.8).all()


class TestKelly:
    """Tests for Fractional Kelly Sizing."""

    def test_basic_kelly_calculation(self) -> None:
        """Kelly fraction for p=0.6, b=1.0 should equal (0.6*1 - 0.4)/1 = 0.2.

        Half-Kelly should equal 0.10.
        """
        half_k = compute_kelly_fraction(p_win=0.6, win_loss_ratio=1.0, fraction=0.5)
        assert np.isclose(half_k, 0.10)

    def test_negative_edge_returns_zero(self) -> None:
        """If win probability is below breakeven, allocation must be 0."""
        k = compute_kelly_fraction(p_win=0.4, win_loss_ratio=1.0, fraction=0.5)
        assert k == 0.0

    def test_meta_gated_kelly(self) -> None:
        """Meta gating should reject trades where confidence is below threshold."""
        # Low confidence -> 0
        low_alloc = compute_meta_gated_kelly(meta_probability=0.45, prob_threshold=0.5)
        assert low_alloc == 0.0

        # High confidence -> positive allocation
        high_alloc = compute_meta_gated_kelly(meta_probability=0.70, prob_threshold=0.5)
        assert high_alloc > 0.0


class TestMeucciEntropyPooling:
    """Tests for Meucci Entropy Pooling framework."""

    def test_entropy_pooling_uniform_prior(self, sample_returns_matrix: pd.DataFrame) -> None:
        """With no constraints, posterior probabilities should equal prior uniform."""
        from argus_portfolio.meucci import entropy_pooling

        res = entropy_pooling(sample_returns_matrix)
        assert np.isclose(res.relative_entropy, 0.0, atol=1e-6)
        assert np.allclose(res.posterior_probabilities, res.prior_probabilities, atol=1e-5)
        assert np.isclose(res.effective_scenarios, len(sample_returns_matrix), rtol=0.01)

    def test_entropy_pooling_absolute_view(self, sample_returns_matrix: pd.DataFrame) -> None:
        """Posterior mean should match target constraint for specified asset."""
        from argus_portfolio.meucci import add_expected_return_view, entropy_pooling

        target_mu = 0.002  # Bullish view on ASSET_1
        a_eq, b_eq = add_expected_return_view(
            sample_returns_matrix, asset_name="ASSET_1", target_mean=target_mu, view_type="eq"
        )

        res = entropy_pooling(sample_returns_matrix, a_eq=a_eq, b_eq=b_eq)
        assert np.isclose(res.posterior_mean["ASSET_1"], target_mu, atol=1e-4)
        assert res.relative_entropy > 0.0
        assert np.isclose(np.sum(res.posterior_probabilities), 1.0)

    def test_entropy_pooling_relative_view(self, sample_returns_matrix: pd.DataFrame) -> None:
        """Posterior spread should reflect outperformance constraint."""
        from argus_portfolio.meucci import add_relative_outperformance_view, entropy_pooling

        target_spread = 0.0015
        a_ineq, b_ineq = add_relative_outperformance_view(
            sample_returns_matrix,
            long_asset="ASSET_1",
            short_asset="ASSET_2",
            target_spread=target_spread,
            view_type="ge",
        )

        res = entropy_pooling(sample_returns_matrix, a_ineq=a_ineq, b_ineq=b_ineq)
        realized_spread = res.posterior_mean["ASSET_1"] - res.posterior_mean["ASSET_2"]
        assert realized_spread >= target_spread - 1e-4


class TestOptimalExecution:
    """Tests for Almgren-Chriss and Avellaneda-Stoikov execution simulators."""

    def test_almgren_chriss_trajectory_monotonic(self) -> None:
        """Holdings trajectory should start at X_0 and monotonically decrease to 0."""
        from argus_portfolio.execution.optimal_execution import compute_almgren_chriss_schedule

        total_shares = 10000.0
        sched = compute_almgren_chriss_schedule(
            total_shares=total_shares,
            total_time_hours=1.0,
            n_intervals=10,
            daily_volatility=0.015,
            initial_price=150.0,
        )
        assert np.isclose(sched.holdings_trajectory[0], total_shares)
        assert np.isclose(sched.holdings_trajectory[-1], 0.0)
        assert np.isclose(np.sum(sched.trades_per_interval), total_shares)
        # Monotonically decreasing
        diffs = np.diff(sched.holdings_trajectory)
        assert (diffs <= 1e-6).all()
        assert sched.expected_shortfall > 0.0

    def test_avellaneda_stoikov_inventory_skew(self) -> None:
        """Positive inventory should skew reservation price and bid/ask downwards."""
        from argus_portfolio.execution.optimal_execution import compute_avellaneda_stoikov_quotes

        mid_p = 100.0
        # Long inventory (q = +10) -> wants to sell -> lower reservation price
        q_long = compute_avellaneda_stoikov_quotes(mid_price=mid_p, current_inventory=10.0)
        assert q_long.reservation_price < mid_p
        assert q_long.ask_spread < q_long.bid_spread  # Quotes tighter ask to offload inventory

        # Short inventory (q = -10) -> wants to buy -> higher reservation price
        q_short = compute_avellaneda_stoikov_quotes(mid_price=mid_p, current_inventory=-10.0)
        assert q_short.reservation_price > mid_p
        assert q_short.bid_spread < q_short.ask_spread  # Quotes tighter bid to buy back
