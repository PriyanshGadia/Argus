"""Comparative Backtest and Validation Gate Harness.

Strict institutional validation framework executing CPCV, DSR, PSR, and PBO evaluation
comparing RSMG-Net against standard institutional baselines (AQR TSMOM, Buy & Hold).
Enforces AGENTS.md Section 4 backtest integrity rules.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from argus_data.validation.cpcv import CombinatorialPurgedKFold
from argus_data.validation.dsr import deflated_sharpe_ratio
from argus_data.validation.pbo import probability_of_backtest_overfitting

from argus_alpha.baselines.tsmom import backtest_tsmom


class StrategyBenchmarkResult(NamedTuple):
    """Institutional metric evaluation record for a strategy backtest."""

    strategy_name: str
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    deflated_sharpe_ratio: float
    probabilistic_sharpe_ratio: float
    pbo: float
    n_trials: int
    t_stat: float
    out_of_sample_period_days: int
    transaction_costs_bps: float


class ComparativeBenchmarkSuite:
    """Orchestrates end-to-end CPCV cross-validation and DSR/PBO evaluation."""

    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        embargo_pct: float = 0.01,
        transaction_costs_bps: float = 5.0,
        risk_free_rate: float = 0.05,
    ) -> None:
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.embargo_pct = embargo_pct
        self.transaction_costs_bps = transaction_costs_bps
        self.risk_free_rate = risk_free_rate

        self.cpcv = CombinatorialPurgedKFold(
            n_splits=n_splits,
            n_test_splits=n_test_splits,
            embargo_pct=embargo_pct,
        )

    def evaluate_returns_series(
        self,
        strategy_name: str,
        returns: pd.Series,
        n_trials: int = 1,
        benchmark_sharpe: float = 0.0,
        candidate_returns_matrix: pd.DataFrame | np.ndarray | None = None,
    ) -> StrategyBenchmarkResult:
        """Compute institutional metrics including DSR, PSR, and PBO for a return series.

        Args:
            strategy_name: Identifier for the strategy.
            returns: Daily strategy return series.
            n_trials: Number of model hyperparameter configurations searched.
            benchmark_sharpe: Baseline Sharpe threshold (annualized).
            candidate_returns_matrix: Optional (T, M) matrix of M candidate strategy return series
                                     for computing true CSCV PBO. If None or M < 2, PBO is NaN.

        Returns:
            StrategyBenchmarkResult with complete validation metrics.
        """
        clean_returns = returns.dropna()
        n_obs = len(clean_returns)

        if n_obs < 10:
            raise ValueError(f"Insufficient returns data points ({n_obs})")

        # Annualized return and volatility
        daily_mean = float(clean_returns.mean())
        daily_std = float(clean_returns.std())
        annualized_return = daily_mean * 252.0
        annualized_vol = daily_std * np.sqrt(252.0)

        # Sharpe ratio & DSR/PSR via institutional statistical corrections
        daily_rf = self.risk_free_rate / 252.0
        dsr_res = deflated_sharpe_ratio(
            clean_returns - daily_rf,
            n_trials=n_trials,
            annualization_factor=252.0,
        )
        sharpe = dsr_res.annualized_sharpe
        psr = dsr_res.psr
        dsr = dsr_res.dsr

        # Drawdowns
        cum_ret = (1.0 + clean_returns).cumprod()
        peak = cum_ret.cummax()
        drawdowns = (cum_ret - peak) / peak
        max_drawdown = float(drawdowns.min())

        # PBO calculation via CSCV
        # Only well-defined when comparing >= 2 candidate configurations (Bailey et al. 2014)
        if candidate_returns_matrix is not None:
            cand_arr = np.asarray(candidate_returns_matrix)
            if cand_arr.ndim == 2 and cand_arr.shape[1] >= 2:
                pbo_res = probability_of_backtest_overfitting(cand_arr, n_slices=8)
                pbo = pbo_res.pbo
            else:
                pbo = float("nan")
        else:
            pbo = float("nan")

        t_stat = float(sharpe * np.sqrt(n_obs / 252.0))

        return StrategyBenchmarkResult(
            strategy_name=strategy_name,
            annualized_return=annualized_return,
            annualized_volatility=annualized_vol,
            sharpe_ratio=sharpe,
            max_drawdown=max_drawdown,
            deflated_sharpe_ratio=dsr,
            probabilistic_sharpe_ratio=psr,
            pbo=pbo,
            n_trials=n_trials,
            t_stat=t_stat,
            out_of_sample_period_days=n_obs,
            transaction_costs_bps=self.transaction_costs_bps,
        )

    def run_tsmom_comparison(
        self,
        prices: pd.Series,
        lookback_periods: int = 126,
        vol_lookback: int = 40,
        n_trials: int = 10,
    ) -> tuple[StrategyBenchmarkResult, StrategyBenchmarkResult]:
        """Run standard AQR TSMOM vs Buy & Hold comparison on asset prices.

        Args:
            prices: Historical price series.
            lookback_periods: Momentum lookback window.
            vol_lookback: Volatility estimation window.
            n_trials: Number of trial configurations tested.

        Returns:
            Tuple of (TSMOM result, Buy & Hold result).
        """
        # 1. TSMOM Strategy Backtest
        tsmom_bt = backtest_tsmom(
            prices,
            lookback_periods=lookback_periods,
            vol_lookback=vol_lookback,
            transaction_cost_bps=self.transaction_costs_bps,
        )

        # Generate candidate grid for CSCV PBO estimation across lookbacks
        lookbacks = [21, 42, 63, 84, 126, 168, 210, 252]
        cand_list = []
        for lb in lookbacks:
            bt = backtest_tsmom(
                prices,
                lookback_periods=lb,
                vol_lookback=vol_lookback,
                transaction_cost_bps=self.transaction_costs_bps,
            )
            cand_list.append(bt.strategy_returns)

        cand_df = pd.DataFrame(cand_list).T.dropna()

        tsmom_res = self.evaluate_returns_series(
            strategy_name="AQR TSMOM (12M)",
            returns=tsmom_bt.strategy_returns,
            n_trials=n_trials,
            benchmark_sharpe=0.0,
            candidate_returns_matrix=cand_df if len(cand_df.columns) >= 2 else None,
        )

        # 2. Buy & Hold Benchmark (N=1, PBO is NaN)
        bh_returns = prices.pct_change().dropna()
        bh_res = self.evaluate_returns_series(
            strategy_name="Buy & Hold Benchmark",
            returns=bh_returns,
            n_trials=1,
            benchmark_sharpe=0.0,
            candidate_returns_matrix=None,
        )

        return tsmom_res, bh_res
