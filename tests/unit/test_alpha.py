"""Unit tests for argus_alpha: AQR TSMOM baseline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from argus_alpha.baselines.tsmom import (
    backtest_tsmom,
    calculate_tsmom_signals,
)


@pytest.fixture
def trending_price_series() -> pd.Series:
    """Generate a synthetic trending price series."""
    np.random.seed(42)
    n = 600
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    # Positive drift with volatility
    returns = np.random.normal(0.0008, 0.012, size=n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=dates, name="TRENDING_PRICE")


class TestCanonicalBaselines:
    """Tests for canonical textbook quantitative baselines."""

    @pytest.fixture
    def synthetic_cross_section_df(self) -> pd.DataFrame:
        """Create a synthetic multi-asset price matrix."""
        np.random.seed(42)
        n = 350
        dates = pd.date_range("2023-01-01", periods=n, freq="B")
        prices = {}
        for s in ["ASSET_1", "ASSET_2", "ASSET_3", "ASSET_4", "ASSET_5"]:
            drift = np.random.uniform(-0.0005, 0.001)
            rets = np.random.normal(drift, 0.015, n)
            prices[s] = 100.0 * np.exp(np.cumsum(rets))
        return pd.DataFrame(prices, index=dates)

    def test_cross_sectional_momentum(self, synthetic_cross_section_df: pd.DataFrame) -> None:
        """12-1M Momentum should generate dollar-neutral positions."""
        from argus_alpha.baselines.canonical import backtest_cross_sectional_momentum

        res = backtest_cross_sectional_momentum(
            synthetic_cross_section_df, lookback_long=100, skip_recent=10
        )
        assert len(res.daily_returns) > 50
        assert res.weights_df.shape[1] == 5
        # Dollar-neutral weights sum close to 0
        w_sums = res.weights_df.sum(axis=1)
        assert np.allclose(w_sums, 0.0, atol=1e-5)

    def test_short_term_reversal(self, synthetic_cross_section_df: pd.DataFrame) -> None:
        """Short-term reversal should trade contrarian positions."""
        from argus_alpha.baselines.canonical import backtest_short_term_reversal

        res = backtest_short_term_reversal(synthetic_cross_section_df, lookback_days=5)
        assert len(res.daily_returns) > 200
        assert res.annualized_volatility > 0.0

    def test_low_volatility_anomaly(self, synthetic_cross_section_df: pd.DataFrame) -> None:
        """Low-volatility anomaly should generate valid return series."""
        from argus_alpha.baselines.canonical import backtest_low_volatility_anomaly

        res = backtest_low_volatility_anomaly(synthetic_cross_section_df, vol_lookback=30)
        assert len(res.daily_returns) > 200


class TestTSMOM:
    """Tests for Time Series Momentum baseline."""

    def test_tsmom_signals_structure(self, trending_price_series: pd.Series) -> None:
        """TSMOM signals should produce discrete signals and scaled positions."""
        df = calculate_tsmom_signals(
            trending_price_series,
            lookback_periods=126,
            vol_lookback=40,
            target_volatility=0.15,
        )
        assert "signal" in df.columns
        assert "position" in df.columns
        # Signals should be in {-1, 1}
        valid_signals = df["signal"].dropna()
        assert set(valid_signals.unique()).issubset({-1.0, 1.0})

    def test_tsmom_backtest_execution(self, trending_price_series: pd.Series) -> None:
        """TSMOM backtest should run without lookahead and compute metrics."""
        res = backtest_tsmom(
            trending_price_series,
            lookback_periods=126,
            vol_lookback=40,
            target_volatility=0.15,
            transaction_cost_bps=5.0,
        )
        assert len(res.strategy_returns) > 0
        assert res.annualized_volatility > 0
        assert -1.0 <= res.max_drawdown <= 0.0


class TestRSMGNetArchitecture:
    """Tests for RSMG-Net deep spatial-temporal neural network."""

    def test_mamba3_forward_pass(self) -> None:
        """Mamba-3 backbone should preserve sequence lengths and batch dimensions."""
        import torch
        from argus_alpha.models.mamba3 import HybridTemporalBackbone, Mamba3Config

        config = Mamba3Config(d_model=32, d_state=8, n_layers=2, attn_heads=2)
        model = HybridTemporalBackbone(config)

        # Batch 2, seq_len 10, d_model 32
        x = torch.randn(2, 10, 32)
        out = model(x)
        assert out.shape == (2, 10, 32)
        assert not torch.isnan(out).any()

    def test_hetero_gat_forward_pass(self) -> None:
        """HeteroGAT should propagate messages across 3 relation adjacency matrices."""
        import torch
        from argus_alpha.models.graph_att import HeteroGATLayer

        gat = HeteroGATLayer(in_features=32, out_features=32, num_relations=3, num_heads=2)

        # Batch 2, 4 nodes, feature dim 32
        h = torch.randn(2, 4, 32)
        # 3 adjacency matrices (4x4)
        adj_corr = torch.eye(4)
        adj_sector = torch.ones(4, 4)
        adj_leadlag = torch.tensor(
            [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]], dtype=torch.float32
        )

        out = gat(h, [adj_corr, adj_sector, adj_leadlag])
        assert out.shape == (2, 4, 32)
        assert not torch.isnan(out).any()

    def test_signature_encoder_forward_pass(self) -> None:
        """MultiScaleSignatureEncoder should output dense embeddings of size d_model."""
        import torch
        from argus_alpha.models.signature_net import MultiScaleSignatureEncoder

        encoder = MultiScaleSignatureEncoder(
            in_channels=3,
            signature_depth=2,
            d_model=32,
            windows=(5, 10),
        )
        # Batch 4, seq_len 15, in_channels 3
        x = torch.randn(4, 15, 3)
        emb = encoder(x)
        assert emb.shape == (4, 32)
        assert not torch.isnan(emb).any()

    def test_rsmg_net_unified_forward_pass(self) -> None:
        """Full RSMG-Net model should produce expected moves, probabilities, CIs, and signatures."""
        import torch
        from argus_alpha.models.rsmg_net import RSMGNet

        model = RSMGNet(
            in_features=16,
            sig_channels=4,
            sig_depth=2,
            sig_windows=(5, 10),
            d_model=32,
            n_mamba_layers=2,
            num_relations=2,
            num_gat_heads=2,
            num_regime_experts=3,
        )

        # Batch 2, 5 assets, 20 timesteps, 16 features
        x = torch.randn(2, 5, 20, 16)
        adjs = [torch.eye(5), torch.ones(5, 5)]

        out = model(x, adjs)
        assert out.regime_prediction.prob_up.shape == (2, 5)
        assert out.regime_prediction.expected_move.shape == (2, 5)
        assert out.regime_prediction.ci_lower.shape == (2, 5)
        assert out.regime_prediction.ci_upper.shape == (2, 5)
        assert out.regime_prediction.regime_probs.shape == (2, 5, 3)
        assert out.signature_features.shape == (2, 5, 32)
        assert out.temporal_features.shape == (2, 5, 32)
        assert out.spatial_features.shape == (2, 5, 32)
        # Probabilities should be strictly in (0, 1)
        assert (out.regime_prediction.prob_up >= 0.0).all()
        assert (out.regime_prediction.prob_up <= 1.0).all()
        # CIs should be properly ordered: lower <= upper
        assert (out.regime_prediction.ci_lower <= out.regime_prediction.ci_upper).all()


class TestBenchmarkHarness:
    """Tests for institutional backtest validation harness."""

    def test_evaluate_returns_series_metrics(self) -> None:
        """Benchmark harness should compute valid Sharpe, DSR, PSR, and PBO metrics."""
        from argus_alpha.training.backtest_harness import ComparativeBenchmarkSuite

        np.random.seed(42)
        n = 300
        dates = pd.date_range("2023-01-01", periods=n, freq="B")
        returns = pd.Series(np.random.normal(0.0008, 0.01, size=n), index=dates)

        suite = ComparativeBenchmarkSuite(transaction_costs_bps=5.0)
        res = suite.evaluate_returns_series(
            strategy_name="Synthetic Strategy",
            returns=returns,
            n_trials=20,
        )

        assert res.strategy_name == "Synthetic Strategy"
        assert res.annualized_volatility > 0.0
        assert 0.0 <= res.probabilistic_sharpe_ratio <= 1.0
        assert 0.0 <= res.deflated_sharpe_ratio <= 1.0
        # Single stream without candidate matrix has NaN PBO (undefined selection bias per Bailey et al. 2014)
        assert np.isnan(res.pbo)
        assert res.n_trials == 20
        assert res.transaction_costs_bps == 5.0

        # Multi-candidate matrix should calculate valid CSCV PBO in [0, 1]
        cand_matrix = pd.DataFrame(
            {
                "cand_1": returns,
                "cand_2": returns.shift(1).fillna(0),
                "cand_3": returns * -1.0,
            }
        )
        res_multi = suite.evaluate_returns_series(
            strategy_name="Synthetic Strategy Multi",
            returns=returns,
            n_trials=20,
            candidate_returns_matrix=cand_matrix,
        )
        assert 0.0 <= res_multi.pbo <= 1.0

    def test_run_tsmom_comparison(self, trending_price_series: pd.Series) -> None:
        """Harness should execute comparative evaluation between TSMOM and Buy & Hold."""
        from argus_alpha.training.backtest_harness import ComparativeBenchmarkSuite

        suite = ComparativeBenchmarkSuite()
        tsmom_res, bh_res = suite.run_tsmom_comparison(
            trending_price_series,
            lookback_periods=60,
            vol_lookback=20,
            n_trials=5,
        )

        assert tsmom_res.strategy_name == "AQR TSMOM (12M)"
        assert bh_res.strategy_name == "Buy & Hold Benchmark"
        assert tsmom_res.annualized_volatility > 0.0
        assert bh_res.annualized_volatility > 0.0


class TestWorldQuantBrain:
    """Tests for WorldQuant BRAIN alpha generation and validation."""

    def test_canonical_alphas_and_payloads(self) -> None:
        """BRAIN alphas should produce valid simulation payload schemas."""
        from argus_alpha.submission.wq_brain import WorldQuantBrainClient

        client = WorldQuantBrainClient()
        alphas = client.get_canonical_alphas()
        assert len(alphas) >= 4

        for alpha in alphas:
            assert client.validate_expression_syntax(alpha.code) is True
            payload = alpha.to_simulation_payload()
            assert payload["type"] == "REGULAR"
            assert payload["settings"]["language"] == "FASTEXPR"
            assert payload["regular"] == alpha.code


class TestRSMGLite:
    """Tests for RSMG-Lite tabular gradient boosted tree baseline."""

    def test_rsmg_lite_fit_predict_and_trainer(self) -> None:
        """RSMGLiteModel and RSMGLiteTrainer should fit and generate valid market-neutral returns."""
        import torch
        from argus_alpha.models.rsmg_lite import RSMGLiteModel, RSMGLiteTrainer
        from argus_alpha.training.dataset import ProcessedCrossSection

        # Synthetic cross-section: 30 timesteps, 4 assets, seq_len 10, 6 features
        np.random.seed(42)
        torch.manual_seed(42)
        b, n, t, f = 30, 4, 10, 6
        features = torch.randn(b, n, t, f)
        labels = torch.randint(0, 2, (b, n))
        fwd_rets = torch.randn(b, n) * 0.02
        corr_adj = torch.stack([torch.eye(n) for _ in range(b)])
        sector_adj = torch.ones(n, n)
        lead_lag_adj = torch.eye(n)
        symbols = ["ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"]
        timestamps = pd.date_range("2024-01-01", periods=b, freq="D")

        cs = ProcessedCrossSection(
            features=features,
            labels=labels,
            forward_returns=fwd_rets,
            corr_adj=corr_adj,
            sector_adj=sector_adj,
            lead_lag_adj=lead_lag_adj,
            symbols=symbols,
            timestamps=timestamps,
            feature_names=[f"f_{i}" for i in range(f)],
        )

        # 1. Test model directly
        x_tab = np.random.randn(100, 30)
        y_ret = x_tab[:, 0] * 0.05 + np.random.randn(100) * 0.01
        y_dir = (x_tab[:, 1] > 0).astype(int)
        model = RSMGLiteModel(max_iter=20, min_samples_leaf=5)
        model.fit(x_tab, y_ret, y_dir)

        # Test cross section with distinct values
        x_test_cs = np.array(
            [
                [1.0, 2.0] + [0.0] * 28,
                [-1.0, -2.0] + [0.0] * 28,
                [0.5, -0.5] + [0.0] * 28,
                [-0.5, 0.5] + [0.0] * 28,
            ]
        )
        pred = model.predict_cross_section(x_test_cs)
        assert pred.expected_return.shape == (4,)
        assert pred.prob_up.shape == (4,)
        assert pred.market_neutral_weights.shape == (4,)
        # Market neutral weights sum to ~0
        assert np.isclose(np.sum(pred.market_neutral_weights), 0.0, atol=1e-5)
        # Gross leverage sum |w_i| == 1.0 when dispersion exists
        assert np.isclose(np.sum(np.abs(pred.market_neutral_weights)), 1.0, atol=1e-5)

        # 2. Test trainer with train/val split
        trainer = RSMGLiteTrainer(max_iter=15)
        train_idx = np.arange(0, 20)
        val_idx = np.arange(20, 30)
        res = trainer.train_and_evaluate(cs, train_idx, val_idx)

        assert len(res.oos_strategy_returns) == 10
        assert len(res.oos_predictions_df) == 10 * 4
        assert res.candidate_returns_matrix.shape == (10, 4)
        assert "family_importances_pct" in res.feature_importances

    def test_rsmg_lite_nested_cv_search(self) -> None:
        """RSMGLiteNestedCV should perform grid search, record trials count, and evaluate OOS."""
        import torch
        from argus_alpha.models.rsmg_lite import RSMGLiteNestedCV
        from argus_alpha.training.dataset import ProcessedCrossSection

        np.random.seed(42)
        torch.manual_seed(42)
        b, n, t, f = 24, 4, 5, 4
        features = torch.randn(b, n, t, f)
        labels = torch.randint(0, 2, (b, n))
        fwd_rets = torch.randn(b, n) * 0.02
        corr_adj = torch.stack([torch.eye(n) for _ in range(b)])

        cs = ProcessedCrossSection(
            features=features,
            labels=labels,
            forward_returns=fwd_rets,
            corr_adj=corr_adj,
            sector_adj=torch.eye(n),
            lead_lag_adj=torch.eye(n),
            symbols=["A", "B", "C", "D"],
            timestamps=pd.date_range("2024-01-01", periods=b, freq="D"),
            feature_names=["f1", "f2", "f3", "f4"],
        )

        grid = [
            {"max_depth": 3, "learning_rate": 0.05, "max_iter": 10},
            {"max_depth": 5, "learning_rate": 0.01, "max_iter": 10},
        ]
        searcher = RSMGLiteNestedCV(param_grid=grid, random_state=42)
        res, summary = searcher.search_and_evaluate(
            cs, train_indices=np.arange(0, 16), val_indices=np.arange(16, 24)
        )

        assert summary["n_trials"] == 2
        assert "best_params" in summary
        assert len(res.oos_strategy_returns) == 8


class TestRSMGNetPresets:
    """Test suite for RSMG-Net configuration presets."""

    def test_config_presets(self) -> None:
        """Config presets should initialize valid hyperparameters."""
        import torch
        from argus_alpha.models.rsmg_net import RSMGNet, RSMGNetConfig

        compact_cfg = RSMGNetConfig.compact(in_features=8)
        assert compact_cfg.d_model == 32
        assert compact_cfg.n_mamba_layers == 1
        assert compact_cfg.num_regime_experts == 2

        std_cfg = RSMGNetConfig.standard(in_features=8)
        assert std_cfg.d_model == 64
        assert std_cfg.n_mamba_layers == 2

        deep_cfg = RSMGNetConfig.deep(in_features=32)
        assert deep_cfg.d_model == 128
        assert deep_cfg.n_mamba_layers == 4

        # Verify compact model forward pass
        model = RSMGNet(
            in_features=compact_cfg.in_features,
            d_model=compact_cfg.d_model,
            n_mamba_layers=compact_cfg.n_mamba_layers,
            num_regime_experts=compact_cfg.num_regime_experts,
        )
        x = torch.randn(2, 4, 10, 8)
        adjs = [torch.eye(4) for _ in range(3)]
        out = model(x, adjs)
        assert out.regime_prediction.prob_up.shape == (2, 4)


class TestOfflineEvaluator:
    """Test suite for zero-compute offline prediction evaluation CLI."""

    def test_offline_evaluator_direct_csv(self, tmp_path: Path) -> None:
        """Evaluator should parse candidate matrix CSV and compute valid DSR/PBO metrics."""
        from scripts.evaluate_oos_predictions import evaluate_predictions_artifact

        np.random.seed(42)
        n = 200
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        cand_df = pd.DataFrame(
            {
                "composite": np.random.normal(0.0005, 0.01, size=n),
                "cand_b": np.random.normal(0.0002, 0.01, size=n),
                "cand_c": np.random.normal(-0.0001, 0.01, size=n),
            },
            index=dates,
        )
        csv_file = tmp_path / "test_candidates.csv"
        cand_df.to_csv(csv_file)

        results = evaluate_predictions_artifact(str(csv_file), n_trials=10)
        assert len(results) == 1
        r = results[0]
        assert r.annualized_volatility > 0.0
        assert 0.0 <= r.pbo <= 1.0
        assert r.n_trials == 10

    def test_offline_evaluator_dynamic_n_trials_from_card(self, tmp_path: Path) -> None:
        """Evaluator should dynamically extract exact trial count N from experiment card."""
        import json

        from scripts.evaluate_oos_predictions import evaluate_predictions_artifact

        run_dir = tmp_path / "test_run"
        run_dir.mkdir()

        # Create experiment card specifying exact N=12
        card = {
            "run_id": "TEST_CARD_01",
            "n_assets": 50,
            "rsmg_lite": {"n_trials": 12, "sharpe": 0.5},
            "rsmg_net": {"n_trials": 4, "sharpe": 0.3},
        }
        with open(run_dir / "experiment_card.json", "w") as f:
            json.dump(card, f)

        # Create dummy candidate CSV
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        cand_df = pd.DataFrame({"composite": np.random.normal(0.0005, 0.01, 100)}, index=dates)
        cand_df.to_csv(run_dir / "rsmg_lite_candidate_returns.csv")

        # Create dummy net series
        net_df = pd.DataFrame({"net_ret": np.random.normal(0.0003, 0.01, 100)}, index=dates)
        net_df.to_csv(run_dir / "rsmg_net_oos_returns.csv")

        # Evaluate without specifying trials (default CLI is 20, but card should override to 12 and 4)
        results = evaluate_predictions_artifact(str(run_dir), n_trials=20)
        assert len(results) == 2
        lite_res = results[0]
        net_res = results[1]
        assert lite_res.n_trials == 12
        assert "N=12" in lite_res.strategy_name
        assert net_res.n_trials == 4
        assert "N=4" in net_res.strategy_name
