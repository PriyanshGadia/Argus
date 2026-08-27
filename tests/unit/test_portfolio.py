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
