"""Deflated Sharpe Ratio (DSR) and Probabilistic Sharpe Ratio (PSR).

Based on Bailey & López de Prado (2014), 'The Deflated Sharpe Ratio: Correcting for
Selection Bias, Backtest Overfitting and Non-Normality', Journal of Portfolio Management.

DSR adjusts the raw Sharpe ratio for:
1. Non-normality (skewness and kurtosis of returns).
2. Sample length (track record length T).
3. Selection bias / multiple testing (number of trials N and variance of trial Sharpes).
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


class DSRResult(NamedTuple):
    """Result of Deflated Sharpe Ratio computation."""

    sharpe_ratio: float
    annualized_sharpe: float
    psr: float
    dsr: float
    expected_max_sr: float
    skewness: float
    kurtosis: float
    n_samples: int
    n_trials: int


def calculate_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    annualization_factor: float = 252.0,
) -> tuple[float, float]:
    """Compute period and annualized Sharpe ratio.

    Args:
        returns: Array or Series of periodic returns.
        risk_free_rate: Periodic risk-free rate (default 0.0).
        annualization_factor: Number of periods per year (e.g. 252 for daily).

    Returns:
        Tuple of (period_sharpe, annualized_sharpe).
    """
    excess_returns = np.asarray(returns) - risk_free_rate
    mean = np.mean(excess_returns)
    std = np.std(excess_returns, ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0, 0.0
    sr = float(mean / std)
    annualized_sr = float(sr * np.sqrt(annualization_factor))
    return sr, annualized_sr


def probabilistic_sharpe_ratio(
    observed_sr: float,
    benchmark_sr: float = 0.0,
    n_samples: int = 252,
    skewness: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Compute the Probabilistic Sharpe Ratio (PSR).

    Calculates the probability that the true Sharpe ratio is greater than benchmark_sr,
    taking into account the sample size and return non-normality.

    Args:
        observed_sr: Estimated Sharpe ratio from data.
        benchmark_sr: Benchmark Sharpe ratio to beat (default 0.0).
        n_samples: Number of return observations (T).
        skewness: Return skewness (gamma_3).
        kurt: Return kurtosis (gamma_4, Pearson kurtosis where normal = 3.0).

    Returns:
        PSR value in [0, 1].
    """
    if n_samples <= 2:
        return 0.5

    # Variance of Sharpe ratio estimator under non-normality (Mertens, 2002)
    var_sr = (1.0 - skewness * observed_sr + ((kurt - 1.0) / 4.0) * (observed_sr**2)) / (
        n_samples - 1.0
    )

    if var_sr <= 0:
        return 1.0 if observed_sr > benchmark_sr else 0.0

    z = (observed_sr - benchmark_sr) / np.sqrt(var_sr)
    return float(norm.cdf(z))


def expected_max_sharpe(
    n_trials: int,
    var_trials_sr: float,
    mean_trials_sr: float = 0.0,
) -> float:
    """Compute the expected maximum Sharpe ratio under the null hypothesis of no alpha.

    Approximates E[max_{1..N} {SR_n}] using Extreme Value Theory (Euler-Mascheroni constant).

    Args:
        n_trials: Number of strategy configurations tested (N).
        var_trials_sr: Variance of estimated Sharpe ratios across all N trials.
        mean_trials_sr: Mean Sharpe ratio across trials (typically 0 under null).

    Returns:
        Expected maximum Sharpe ratio.
    """
    if n_trials <= 1:
        return mean_trials_sr

    euler_mascheroni = 0.5772156649015328606
    std_sr = np.sqrt(var_trials_sr)

    # EVT approximation: (1 - gamma)*Z^{-1}(1 - 1/N) + gamma*Z^{-1}(1 - 1/(N*e))
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))

    expected_z = (1.0 - euler_mascheroni) * z1 + euler_mascheroni * z2
    return float(mean_trials_sr + std_sr * expected_z)


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    n_trials: int = 1,
    var_trials_sr: float | None = None,
    annualization_factor: float = 252.0,
) -> DSRResult:
    """Calculate the Deflated Sharpe Ratio (DSR) for a strategy's returns.

    DSR is the PSR evaluated against a benchmark Sharpe equal to the expected maximum
    Sharpe ratio from running n_trials independent tests.

    Args:
        returns: Array or Series of strategy returns.
        n_trials: Total number of strategy configurations / backtests evaluated.
        var_trials_sr: Variance of Sharpe ratios across all tested trials.
                       If None, defaults to estimating it from standard variance of normal SR.
        annualization_factor: Periods per year (252 for daily).

    Returns:
        DSRResult NamedTuple with observed SR, PSR, DSR, and statistical properties.
    """
    rets = np.asarray(returns)
    rets = rets[~np.isnan(rets)]
    n_samples = len(rets)

    if n_samples < 5:
        return DSRResult(
            sharpe_ratio=0.0,
            annualized_sharpe=0.0,
            psr=0.5,
            dsr=0.5,
            expected_max_sr=0.0,
            skewness=0.0,
            kurtosis=3.0,
            n_samples=n_samples,
            n_trials=n_trials,
        )

    sr, ann_sr = calculate_sharpe_ratio(rets, annualization_factor=annualization_factor)
    sk = float(skew(rets))
    # Pearson kurtosis (normal = 3.0)
    kt = float(kurtosis(rets, fisher=False))

    # Calculate baseline PSR against 0.0 benchmark
    psr = probabilistic_sharpe_ratio(
        observed_sr=sr,
        benchmark_sr=0.0,
        n_samples=n_samples,
        skewness=sk,
        kurt=kt,
    )

    # Estimate variance of trials if not provided
    if var_trials_sr is None:
        # Standard asymptotic variance of Sharpe Ratio
        var_trials_sr = (1.0 + 0.5 * sr**2) / n_samples

    # Compute expected maximum Sharpe across N trials
    exp_max_sr = expected_max_sharpe(n_trials=n_trials, var_trials_sr=var_trials_sr)

    # DSR is PSR against the expected max Sharpe
    dsr = probabilistic_sharpe_ratio(
        observed_sr=sr,
        benchmark_sr=exp_max_sr,
        n_samples=n_samples,
        skewness=sk,
        kurt=kt,
    )

    return DSRResult(
        sharpe_ratio=sr,
        annualized_sharpe=ann_sr,
        psr=psr,
        dsr=dsr,
        expected_max_sr=exp_max_sr,
        skewness=sk,
        kurtosis=kt,
        n_samples=n_samples,
        n_trials=n_trials,
    )
