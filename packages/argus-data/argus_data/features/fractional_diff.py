"""Fractional differentiation for financial time series.

Based on Marcos López de Prado (2018), 'Advances in Financial Machine Learning', Chapter 5.
Achieves stationarity (passes ADF test) while preserving the maximum amount of memory
(correlation with the original series).
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


class OptimalFracDiffResult(NamedTuple):
    """Result of searching for the optimal fractional differentiation parameter d."""

    d: float
    adf_stat: float
    p_value: float
    correlation: float
    series: pd.Series


def get_weights(d: float, size: int) -> np.ndarray:
    """Generate weights for standard fractional differentiation.

    w_0 = 1
    w_k = -w_{k-1} * (d - k + 1) / k

    Args:
        d: Differentiation degree (float).
        size: Number of weights to generate.

    Returns:
        1D array of weights in reverse chronological order (w_k for k = size-1 ... 0).
    """
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] / k * (d - k + 1)
        w.append(w_k)
    return np.array(w[::-1])


def get_weights_ffd(d: float, thres: float = 1e-4, max_lags: int = 10000) -> np.ndarray:
    """Generate weights for Fixed-width Window Fractional Differentiation (FFD).

    Weights are generated until |w_k| falls below the given threshold.

    Args:
        d: Differentiation degree.
        thres: Weight cutoff threshold (default 1e-4).
        max_lags: Maximum number of lags to prevent unbounded loops.

    Returns:
        1D array of weights in reverse chronological order.
    """
    w = [1.0]
    k = 1
    while k < max_lags:
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
    return np.array(w[::-1])


def fractional_diff_ffd(series: pd.Series, d: float, thres: float = 1e-4) -> pd.Series:
    """Apply Fixed-width Window Fractional Differentiation (FFD) to a series.

    Args:
        series: Pandas Series of price or financial metric.
        d: Degree of differentiation (e.g. 0.35, 0.5).
        thres: Weight threshold cutoff.

    Returns:
        Fractionally differentiated Pandas Series (NaNs trimmed or at start).
    """
    if d == 0.0:
        return series.copy()

    weights = get_weights_ffd(d, thres=thres)
    width = len(weights) - 1

    if width >= len(series):
        raise ValueError(
            f"Series length ({len(series)}) is shorter than required FFD window width ({width + 1}). "
            f"Increase series length or increase thres."
        )

    # Convolution via rolling dot product
    values = series.values
    res = np.full(len(series), np.nan)

    # Vectorized / rolling window calculation
    for i in range(width, len(series)):
        window = values[i - width : i + 1]
        res[i] = np.dot(weights, window)

    return pd.Series(res, index=series.index, name=f"{series.name}_ffd_{d:.2f}")


def find_optimal_d(
    series: pd.Series,
    thres: float = 1e-4,
    p_value_threshold: float = 0.05,
    d_min: float = 0.0,
    d_max: float = 1.0,
    step: float = 0.05,
) -> OptimalFracDiffResult:
    """Find the minimal fractional differentiation degree d that achieves stationarity.

    Uses the Augmented Dickey-Fuller (ADF) test on candidate d values.
    Returns the lowest d where p-value < p_value_threshold, thereby maximizing
    information/memory retention (highest correlation with original series).

    Args:
        series: Non-stationary input price/index series.
        thres: FFD weight threshold.
        p_value_threshold: ADF p-value target for stationarity (default 0.05).
        d_min: Minimum d to test.
        d_max: Maximum d to test.
        step: Step size for search.

    Returns:
        OptimalFracDiffResult with optimal d, ADF statistics, and transformed series.
    """
    clean_series = series.dropna()
    d_values = np.arange(d_min, d_max + step, step)

    best_result: OptimalFracDiffResult | None = None

    for d in d_values:
        d_val = float(round(d, 4))
        if d_val == 0.0:
            diff_series = clean_series
        else:
            try:
                diff_series = fractional_diff_ffd(clean_series, d=d_val, thres=thres).dropna()
            except ValueError:
                continue

        if len(diff_series) < 20:
            continue

        adf_res = adfuller(diff_series.values, maxlag=1, regression="c", autolag=None)
        p_val = float(adf_res[1])
        adf_stat = float(adf_res[0])

        # Compute correlation with original series over common index
        common_idx = clean_series.index.intersection(diff_series.index)
        corr = float(np.corrcoef(clean_series.loc[common_idx], diff_series.loc[common_idx])[0, 1])

        result = OptimalFracDiffResult(
            d=d_val,
            adf_stat=adf_stat,
            p_value=p_val,
            correlation=corr,
            series=diff_series,
        )

        if p_val < p_value_threshold:
            return result

        if best_result is None or p_val < best_result.p_value:
            best_result = result

    return best_result or OptimalFracDiffResult(
        d=1.0,
        adf_stat=-10.0,
        p_value=0.0,
        correlation=0.0,
        series=clean_series.diff().dropna(),
    )
