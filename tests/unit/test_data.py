"""Unit tests for argus_data: Fractional Diff, Labeling, CPCV, DSR, PBO."""

import numpy as np
import pandas as pd
import pytest
from argus_data.features.fractional_diff import (
    find_optimal_d,
    fractional_diff_ffd,
    get_weights,
    get_weights_ffd,
)
from argus_data.features.labeling import (
    apply_meta_labeling,
    get_daily_volatility,
    get_triple_barrier_labels,
)
from argus_data.validation.causal import (
    benjamini_hochberg_fdr,
    double_ml_factor_effect,
)
from argus_data.validation.cpcv import (
    CombinatorialPurgedKFold,
)
from argus_data.validation.dsr import (
    calculate_sharpe_ratio,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)
from argus_data.validation.pbo import probability_of_backtest_overfitting

# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_price_series() -> pd.Series:
    """Generate a synthetic geometric random walk price series."""
    np.random.seed(42)
    n = 250
    dates = pd.date_range("2024-01-01", periods=n, freq="B", tz="UTC")
    returns = np.random.normal(0.0005, 0.015, size=n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=dates, name="CLOSE")


# ---------------------------------------------------------------------------
# 1. Fractional Differentiation Tests
# ---------------------------------------------------------------------------


class TestFractionalDiff:
    """Tests for Fractional Differentiation (FFD) based on AFML Ch. 5."""

    def test_weights_generation(self) -> None:
        """Weights for d=1 should equal [1, -1] for first differences."""
        w = get_weights(d=1.0, size=2)
        assert np.isclose(w[0], -1.0)
        assert np.isclose(w[1], 1.0)

    def test_weights_ffd_threshold(self) -> None:
        """FFD weights should truncate once magnitude drops below threshold."""
        w = get_weights_ffd(d=0.5, thres=1e-3)
        assert len(w) > 1
        # Sum of absolute weights should be bounded
        assert np.all(np.abs(w) >= 1e-4)

    def test_fractional_diff_d0(self, sample_price_series: pd.Series) -> None:
        """d=0 should return identical series."""
        res = fractional_diff_ffd(sample_price_series, d=0.0)
        assert np.allclose(res.values, sample_price_series.values)

    def test_fractional_diff_stationarity_search(self, sample_price_series: pd.Series) -> None:
        """find_optimal_d should return d in [0, 1] with p-value < 0.05."""
        res = find_optimal_d(sample_price_series, d_min=0.1, d_max=1.0, step=0.1)
        assert 0.0 <= res.d <= 1.0
        assert res.p_value <= 0.05
        assert res.correlation > 0.0  # Preserves positive correlation with price


# ---------------------------------------------------------------------------
# 2. Labeling & Meta-Labeling Tests
# ---------------------------------------------------------------------------


class TestLabeling:
    """Tests for Triple-Barrier & Meta-Labeling based on AFML Ch. 3."""

    def test_daily_volatility(self, sample_price_series: pd.Series) -> None:
        """Daily volatility should be positive and bounded."""
        vol = get_daily_volatility(sample_price_series, span=20)
        assert len(vol.dropna()) > 0
        assert (vol.dropna() > 0).all()

    def test_triple_barrier_labels(self, sample_price_series: pd.Series) -> None:
        """Triple-barrier labels should be categorical in {-1, 0, 1}."""
        res = get_triple_barrier_labels(
            sample_price_series,
            holding_period=pd.to_timedelta(5, unit="D"),
            pt_sl=(1.0, 1.0),
            vol_span=20,
        )
        assert set(res.labels.unique()).issubset({-1, 0, 1})
        assert len(res.returns) == len(res.labels)

    def test_meta_labeling(self) -> None:
        """Meta-labeling should produce binary 1 for profitable trades, 0 otherwise."""
        dates = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
        primary_signals = pd.Series([1, 1, -1, -1], index=dates)
        realized_returns = pd.Series([0.02, -0.01, -0.03, 0.01], index=dates)

        meta = apply_meta_labeling(primary_signals, realized_returns)
        # Expected:
        # Long + positive ret -> 1
        # Long + negative ret -> 0
        # Short + negative ret -> 1
        # Short + positive ret -> 0
        assert list(meta.values) == [1, 0, 1, 0]


# ---------------------------------------------------------------------------
# 3. CPCV Tests
# ---------------------------------------------------------------------------


class TestCPCV:
    """Tests for Combinatorial Purged Cross-Validation."""

    def test_cpcv_combinatorial_count(self) -> None:
        """C(6, 2) should yield exactly 15 CV folds."""
        cpcv = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2)
        assert cpcv.num_combinations == 15

    def test_cpcv_split_purging(self) -> None:
        """Train indices should not overlap with test label horizons."""
        dates = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
        # 5-day holding period for each event
        events = pd.DataFrame(
            {"t1": dates + pd.to_timedelta(5, unit="D")},
            index=dates,
        )

        cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_splits=1, embargo_pct=0.02)
        folds = list(cpcv.split(events))

        assert len(folds) == 4
        for fold in folds:
            # Train and test should have zero intersection
            intersection = np.intersect1d(fold.train_indices, fold.test_indices)
            assert len(intersection) == 0
            assert len(fold.train_indices) > 0
            assert len(fold.test_indices) > 0


# ---------------------------------------------------------------------------
# 4. DSR / PSR Tests
# ---------------------------------------------------------------------------


class TestDSR:
    """Tests for Deflated Sharpe Ratio and Probabilistic Sharpe Ratio."""

    def test_sharpe_calculation(self) -> None:
        """Sharpe ratio of positive mean returns should be positive."""
        np.random.seed(42)
        rets = np.random.normal(0.001, 0.01, size=252)
        sr, ann_sr = calculate_sharpe_ratio(rets)
        assert sr > 0
        assert ann_sr > sr

    def test_psr_monotonicity(self) -> None:
        """PSR should be higher for larger observed Sharpe ratios."""
        psr_low = probabilistic_sharpe_ratio(observed_sr=0.05, benchmark_sr=0.0, n_samples=252)
        psr_high = probabilistic_sharpe_ratio(observed_sr=0.15, benchmark_sr=0.0, n_samples=252)
        assert psr_high > psr_low

    def test_dsr_deflation_with_trials(self) -> None:
        """DSR should decrease as the number of trials N increases (penalizing multiple testing)."""
        np.random.seed(42)
        rets = np.random.normal(0.001, 0.01, size=500)
        dsr_1_trial = deflated_sharpe_ratio(rets, n_trials=1)
        dsr_100_trials = deflated_sharpe_ratio(rets, n_trials=100)

        # DSR with 100 trials must be lower than with 1 trial due to selection bias penalty
        assert dsr_100_trials.dsr < dsr_1_trial.dsr
        assert dsr_100_trials.expected_max_sr > dsr_1_trial.expected_max_sr


# ---------------------------------------------------------------------------
# 5. PBO Tests
# ---------------------------------------------------------------------------


class TestPBO:
    """Tests for Probability of Backtest Overfitting (PBO)."""

    def test_pbo_calculation(self) -> None:
        """PBO should return a probability in [0, 1]."""
        np.random.seed(42)
        # Matrix of 20 random strategies over 500 periods (pure noise -> high PBO)
        noise_matrix = np.random.normal(0.0, 0.01, size=(500, 20))
        res = probability_of_backtest_overfitting(noise_matrix, n_slices=8)

        assert 0.0 <= res.pbo <= 1.0
        assert res.n_strategies == 20
        assert len(res.percentile_ranks) == res.n_combinations
        # Pure noise backtest should show high PBO (> 0.3)
        assert res.pbo >= 0.3

    def test_pbo_single_strategy_nan(self) -> None:
        """PBO for N < 2 should return NaN (undefined selection bias per Bailey et al. 2014)."""
        single_stream = np.random.normal(0.001, 0.01, size=(500, 1))
        res = probability_of_backtest_overfitting(single_stream)
        assert np.isnan(res.pbo)
        assert res.n_strategies == 1
        assert res.n_combinations == 0


# ---------------------------------------------------------------------------
# 6. Causal Factor Screening Tests
# ---------------------------------------------------------------------------


class TestCausalFactor:
    """Tests for de Prado's Causal Factor Screening via Double Machine Learning (DML)."""

    def test_double_ml_causal_effect(self) -> None:
        """DML should correctly estimate positive causal effect on synthetic data."""
        np.random.seed(42)
        n = 200
        # Confounders: market return and volatility
        z = np.random.normal(0, 1, size=(n, 2))

        # True factor X has true causal coefficient +0.5 on Y
        # but is also confounded by Z
        x = 0.8 * z[:, 0] + np.random.normal(0, 0.5, size=n)
        # Outcome Y depends on true causal factor X (+0.5) and confounder Z
        y = 0.5 * x + 1.2 * z[:, 0] - 0.7 * z[:, 1] + np.random.normal(0, 0.3, size=n)

        res = double_ml_factor_effect(factor=x, forward_returns=y, confounders=z, n_folds=3)
        assert res.is_causally_valid is True
        assert np.isclose(res.causal_effect, 0.5, atol=0.2)
        assert res.p_value < 0.05

    def test_fdr_control(self) -> None:
        """Benjamini-Hochberg should control false discoveries."""
        p_values = np.array([0.001, 0.004, 0.02, 0.35, 0.82])
        mask = benjamini_hochberg_fdr(p_values, q_target=0.05)
        assert mask[0] is True or mask[0] == 1  # 0.001 passes
        assert mask[-1] is False or mask[-1] == 0  # 0.82 fails


# ---------------------------------------------------------------------------
# 7. Rough Volatility & Hurst Parameter Tests
# ---------------------------------------------------------------------------


class TestRoughVolatility:
    """Tests for Rough Volatility and Hurst exponent estimation."""

    def test_estimate_hurst_ghe_subdiffusive(self) -> None:
        """GHE should estimate H < 0.5 for rough fractional Brownian motion simulation."""
        from argus_data.features.rough_vol import estimate_hurst_ghe

        np.random.seed(42)
        n = 300
        # Simulate rough log-volatility process with negative auto-correlations
        increments = np.random.normal(0, 0.05, size=n)
        # Create anti-persistent / rough increments
        rough_log_vol = np.cumsum(increments - 0.4 * np.roll(increments, 1))

        est = estimate_hurst_ghe(rough_log_vol, q=1.0, max_lag=15, min_lag=1)
        assert 0.01 <= est.hurst <= 0.99
        assert est.r_squared > 0.5
        assert est.is_rough is True
        assert len(est.lags) > 5

    def test_estimate_hurst_rs(self) -> None:
        """R/S analysis should produce valid Hurst parameter."""
        from argus_data.features.rough_vol import estimate_hurst_rs

        np.random.seed(42)
        n = 200
        series = np.cumsum(np.random.normal(0, 1, size=n))
        est = estimate_hurst_rs(series, min_chunk=10, num_scales=5)
        assert 0.01 <= est.hurst <= 0.99
        assert est.r_squared >= 0.0

    def test_rough_volatility_features_pipeline(self, sample_price_series: pd.Series) -> None:
        """Rough volatility pipeline should produce rolling features without lookahead."""
        from argus_data.features.rough_vol import compute_rough_volatility_features

        df_feats = compute_rough_volatility_features(
            sample_price_series,
            window_days=40,
            vol_lookback=10,
            ghe_max_lag=10,
        )
        assert "realized_vol_annualized" in df_feats.columns
        assert "rolling_hurst" in df_feats.columns
        assert "roughness_spread" in df_feats.columns
        assert "is_rough_regime" in df_feats.columns
        assert len(df_feats) == len(sample_price_series)


# ---------------------------------------------------------------------------
# 8. Path Signatures Tests
# ---------------------------------------------------------------------------


class TestPathSignatures:
    """Tests for Path Signatures and Lead-Lag transformation."""

    def test_lead_lag_transform_dimensions(self) -> None:
        """Lead-lag transform of (L, d) path should yield (2L - 1, 2d)."""
        from argus_data.features.signatures import lead_lag_transform

        path = np.array([[1.0, 2.0], [1.5, 2.2], [1.8, 2.1], [2.0, 2.5]])
        ll = lead_lag_transform(path)
        assert ll.shape == (2 * len(path) - 1, 2 * 2)
        # Check starting point equality: (x0, x0)
        assert np.allclose(ll[0], [1.0, 2.0, 1.0, 2.0])

    def test_time_augmentation(self) -> None:
        """Time augmentation should add normalized time in [0, 1]."""
        from argus_data.features.signatures import time_augment_path

        path = np.array([[10.0], [12.0], [15.0]])
        aug = time_augment_path(path)
        assert aug.shape == (3, 2)
        assert np.isclose(aug[0, 0], 0.0)
        assert np.isclose(aug[-1, 0], 1.0)

    def test_compute_path_signature_chen_identity(self) -> None:
        """Path signature of straight line should match exact analytical powers: inc^k / k!."""
        from argus_data.features.signatures import compute_path_signature

        # 1D straight path from 0 to 2
        path = np.array([[0.0], [1.0], [2.0]])
        sig = compute_path_signature(path, depth=3)
        # For 1D increment of +2: level 1 = 2, level 2 = 2^2/2 = 2, level 3 = 2^3/6 = 4/3
        assert len(sig) == 3
        assert np.isclose(sig[0], 2.0)
        assert np.isclose(sig[1], 2.0)
        assert np.isclose(sig[2], 4.0 / 3.0)

    def test_extract_rolling_signatures(self, sample_price_series: pd.Series) -> None:
        """Rolling signature transformer should output tabular features aligned with index."""
        from argus_data.features.signatures import extract_rolling_signatures

        df_stream = pd.DataFrame(
            {
                "price": sample_price_series.values,
                "vol": np.abs(sample_price_series.pct_change().fillna(0).values),
            },
            index=sample_price_series.index,
        )
        sig_df = extract_rolling_signatures(
            df_stream,
            window_length=15,
            depth=2,
            use_lead_lag=False,
            use_time_augment=False,
        )
        # 2D input with depth 2 -> 2 + 4 = 6 signature features
        assert sig_df.shape[1] == 6
        assert len(sig_df) == len(sample_price_series)
        # First 14 rows should be NaN before window fills
        assert sig_df.iloc[0:14].isna().all().all()
        # Row 15 onwards should be finite
        assert np.isfinite(sig_df.iloc[15:]).all().all()


# ---------------------------------------------------------------------------
# 9. Universe Catalog Tests
# ---------------------------------------------------------------------------


class TestUniverse:
    """Tests for multi-asset universe definitions."""

    def test_nifty_and_crypto_universes(self) -> None:
        """Universe retrieval should return structured asset metadata."""
        from argus_data.ingest.universe import get_universe

        nifty50 = get_universe("NIFTY_50")
        assert len(nifty50) == 50
        assert nifty50[0].symbol == "RELIANCE.NS"
        assert nifty50[0].sector == "Energy"

        nifty10 = get_universe("NIFTY_10")
        assert len(nifty10) == 10

        crypto = get_universe("CRYPTO")
        assert len(crypto) >= 6
        assert crypto[0].symbol == "BTC-USD"

        cross_asset = get_universe("CROSS_ASSET")
        assert len(cross_asset) == 14


class TestDataIntegrityAudit:
    """Tests for Data Integrity Audit protocol."""

    def test_audit_single_ticker_mock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Audit should catch insufficient bars or large gaps."""
        from scripts.audit_data_integrity import audit_single_ticker

        # Mock yf.Ticker
        class MockTicker:
            def __init__(self, symbol: str) -> None:
                self.symbol = symbol

            def history(self, **kwargs: object) -> pd.DataFrame:
                dates = pd.date_range("2022-01-01", periods=1500, freq="B")
                prices = 100.0 * np.exp(np.cumsum(np.random.normal(0.0005, 0.01, 1500)))
                return pd.DataFrame(
                    {
                        "Open": prices,
                        "High": prices * 1.01,
                        "Low": prices * 0.99,
                        "Close": prices,
                        "Volume": np.random.randint(1000, 100000, 1500),
                    },
                    index=dates,
                )

        monkeypatch.setattr("yfinance.Ticker", MockTicker)
        res, _ = audit_single_ticker("TEST_PASS.NS")
        assert res.status == "PASS"
        assert res.bars_count == 1500
        assert res.split_anomaly_count == 0


class TestPointInTimeFeatureStore:
    """Tests for PointInTimeFeaturePipeline and FeatureStoreRecord."""

    def test_point_in_time_pipeline_compute_and_query(self) -> None:
        """Pipeline should compute features and strictly respect as_of point-in-time boundaries."""
        from argus_data.features.store import PointInTimeFeaturePipeline

        # Create synthetic OHLCV data
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=300, freq="B", tz="UTC")
        prices = 100.0 * np.exp(np.cumsum(np.random.normal(0.0005, 0.01, 300)))
        df_ohlcv = pd.DataFrame(
            {
                "open": prices,
                "high": prices * 1.01,
                "low": prices * 0.99,
                "close": prices,
                "volume": np.random.randint(1000, 100000, 300).astype(float),
            },
            index=dates,
        )

        pipeline = PointInTimeFeaturePipeline(feature_set_name="test_features")
        records = pipeline.compute_symbol_features(
            symbol="INFY.NS",
            df_ohlcv=df_ohlcv,
            hurst_window=30,
            sig_window=15,
            sig_depth=2,
            ffd_threshold=1e-3,
        )
        assert len(records) > 40

        # Query as of date halfway through the series
        mid_date = dates[180].to_pydatetime()
        df_as_of = pipeline.query_as_of(symbol="INFY.NS", as_of_date=mid_date, lookback_bars=20)

        assert not df_as_of.empty
        assert len(df_as_of) <= 20
        assert df_as_of.index.max() <= mid_date
        # Check that records after mid_date are excluded (zero lookahead)
        assert all(t <= mid_date for t in df_as_of.index)
