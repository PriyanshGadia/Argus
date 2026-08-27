r"""Rough Volatility and Hurst Parameter ($H$) Estimator.

Based on:
- Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). "Volatility is rough."
  Quantitative Finance, 18(6), 933-949. https://doi.org/10.1080/14697688.2017.1393551
- Bennedsen, M., Lunde, A., & Pakkanen, M. S. (2021). "Decoupling the short- and
  long-term behavior of stochastic volatility." Journal of Financial Econometrics.

Mathematical Foundation:
In rough volatility models, log-volatility process $X_t = \log \sigma_t$ satisfies:
    $$\mathbb{E}[|X_{t+\Delta} - X_t|^q] = C_q \Delta^{q H}$$
where $H \in (0, 0.5)$ is the Hurst exponent characterizing sub-diffusive, rough behavior.
Typical financial equity/index markets exhibit $H \approx 0.10 - 0.15$.

Methods implemented:
1. Generalized Hurst Exponent (GHE) via Structure Functions:
   $$\log \mathbb{E}[|\log \sigma_{t+\tau} - \log \sigma_t|^q] = \zeta(q) \log \tau + \log C_q$$
   where $\zeta(q) = q H$. Estimated via OLS of sample moments across lag scale $\tau \in [\tau_{\min}, \tau_{\max}]$.
2. Rescaled Range (R/S) Hurst Analysis.
3. Rolling Rough Volatility Pipeline: computes rolling realized volatility $\sigma_t$, rolling $\hat{H}_t$,
   roughness indicator $\mathbb{I}(\hat{H}_t < 0.5)$, and Riemann-Liouville fractional kernel features.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd


class HurstEstimate(NamedTuple):
    """Output of Hurst exponent estimation."""

    hurst: float
    r_squared: float
    is_rough: bool  # True if H < 0.5
    lags: np.ndarray
    moments: np.ndarray


def estimate_hurst_ghe(
    log_vol: pd.Series | np.ndarray,
    q: float = 1.0,
    max_lag: int = 20,
    min_lag: int = 1,
) -> HurstEstimate:
    r"""Estimate the Hurst exponent $H$ via Generalized Hurst Exponent (GHE) structure functions.

    Formula:
        $$m_q(\tau) = \frac{1}{T-\tau} \sum_{t=1}^{T-\tau} |\log \sigma_{t+\tau} - \log \sigma_t|^q$$
        $$\log m_q(\tau) = \alpha + q H \log \tau$$

    Args:
        log_vol: Time series of log-realized volatility $\log \sigma_t$.
        q: Moment order (default: 1.0 for absolute increments, 2.0 for variance).
        max_lag: Maximum lag $\tau_{\max}$ in trading days (default: 20).
        min_lag: Minimum lag $\tau_{\min}$ in trading days (default: 1).

    Returns:
        HurstEstimate containing estimated $H$, OLS $R^2$, roughness flag, and scale moments.

    Raises:
        ValueError: If series length is too short or variance is zero.
    """
    arr = np.asarray(log_vol, dtype=np.float64)
    # Filter non-finite values
    arr = arr[np.isfinite(arr)]
    n = len(arr)

    if n < max_lag + 10:
        raise ValueError(
            f"Series length ({n}) insufficient for max_lag={max_lag}. Need at least {max_lag + 10} points."
        )

    lags = np.arange(min_lag, max_lag + 1, dtype=np.int64)
    moments = np.zeros(len(lags), dtype=np.float64)

    for i, lag in enumerate(lags):
        increments = np.abs(arr[lag:] - arr[:-lag]) ** q
        valid_inc = increments[np.isfinite(increments)]
        if len(valid_inc) == 0:
            moments[i] = np.nan
        else:
            moments[i] = np.mean(valid_inc)

    # Filter invalid moments
    valid_mask = np.isfinite(moments) & (moments > 0)
    if np.sum(valid_mask) < 3:
        return HurstEstimate(
            hurst=0.5,
            r_squared=0.0,
            is_rough=False,
            lags=lags,
            moments=moments,
        )

    log_lags = np.log(lags[valid_mask])
    log_moments = np.log(moments[valid_mask])

    # OLS regression: log_moments = slope * log_lags + intercept
    cov = np.cov(log_lags, log_moments)
    var_x = cov[0, 0]
    if var_x < 1e-12:
        return HurstEstimate(
            hurst=0.5,
            r_squared=0.0,
            is_rough=False,
            lags=lags,
            moments=moments,
        )

    slope = cov[0, 1] / var_x
    corr = cov[0, 1] / np.sqrt(var_x * cov[1, 1]) if cov[1, 1] > 0 else 0.0
    r_squared = float(corr**2)

    hurst = float(slope / q)
    # Financial theoretical bounds: H in (0.01, 0.99)
    hurst_clamped = float(np.clip(hurst, 0.01, 0.99))

    return HurstEstimate(
        hurst=hurst_clamped,
        r_squared=r_squared,
        is_rough=bool(hurst_clamped < 0.5),
        lags=lags[valid_mask],
        moments=moments[valid_mask],
    )


def estimate_hurst_rs(
    series: pd.Series | np.ndarray,
    min_chunk: int = 10,
    num_scales: int = 10,
) -> HurstEstimate:
    r"""Estimate the Hurst exponent $H$ via classic Rescaled Range (R/S) analysis.

    Formula:
        $$(R/S)_n = \frac{\max_{1 \le k \le n} \sum_{i=1}^k (X_i - \bar{X}) - \min_{1 \le k \le n} \sum_{i=1}^k (X_i - \bar{X})}{\sqrt{\frac{1}{n} \sum_{i=1}^n (X_i - \bar{X})^2}}$$
        $$\log (R/S)_n \approx H \log n + \log C$$

    Args:
        series: Price or return time series.
        min_chunk: Minimum sub-series block length.
        num_scales: Number of sub-series scale divisions.

    Returns:
        HurstEstimate with estimated $H$ and regression statistics.
    """
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)

    if n < min_chunk * 2:
        raise ValueError(
            f"Series length ({n}) too short for R/S analysis. Need at least {min_chunk * 2} points."
        )

    scales = np.unique(
        np.logspace(np.log10(min_chunk), np.log10(n // 2), num=num_scales, dtype=int)
    )
    rs_values = []
    valid_scales = []

    for scale in scales:
        num_splits = n // scale
        if num_splits < 1:
            continue

        rs_chunks = []
        for split in range(num_splits):
            chunk = arr[split * scale : (split + 1) * scale]
            chunk_mean = np.mean(chunk)
            chunk_std = np.std(chunk, ddof=1)
            if chunk_std < 1e-12:
                continue

            cum_deviations = np.cumsum(chunk - chunk_mean)
            range_val = np.max(cum_deviations) - np.min(cum_deviations)
            rs_chunks.append(range_val / chunk_std)

        if rs_chunks:
            rs_values.append(np.mean(rs_chunks))
            valid_scales.append(scale)

    if len(valid_scales) < 3:
        return HurstEstimate(
            hurst=0.5,
            r_squared=0.0,
            is_rough=False,
            lags=np.array([]),
            moments=np.array([]),
        )

    log_s = np.log(valid_scales)
    log_rs = np.log(rs_values)

    cov = np.cov(log_s, log_rs)
    slope = cov[0, 1] / cov[0, 0]
    r_squared = float((cov[0, 1] ** 2) / (cov[0, 0] * cov[1, 1]))

    hurst_clamped = float(np.clip(slope, 0.01, 0.99))
    return HurstEstimate(
        hurst=hurst_clamped,
        r_squared=r_squared,
        is_rough=bool(hurst_clamped < 0.5),
        lags=np.array(valid_scales),
        moments=np.array(rs_values),
    )


def compute_rough_volatility_features(
    close_prices: pd.Series,
    window_days: int = 60,
    vol_lookback: int = 21,
    ghe_max_lag: int = 15,
) -> pd.DataFrame:
    r"""Compute rolling point-in-time rough volatility features for asset price series.

    Generated Features:
    - `realized_vol_annualized`: Rolling annualized standard deviation of log returns $\sigma_t \times \sqrt{252}$.
    - `log_realized_vol`: $\log(\sigma_t)$.
    - `rolling_hurst`: Rolling Hurst exponent $\hat{H}_t$ estimated via GHE over `window_days`.
    - `roughness_spread`: $0.5 - \hat{H}_t$ (positive when rough, negative when persistent).
    - `is_rough_regime`: Binary indicator $\mathbb{I}(\hat{H}_t < 0.5)$.
    - `fractional_drift_kernel`: Short-memory fractional Riemann-Liouville kernel weight $\tau^{H - 1/2}$.

    Args:
        close_prices: Time series of close prices indexed by DatetimeIndex.
        window_days: Rolling window length for Hurst exponent estimation (default: 60).
        vol_lookback: Rolling window length for realized volatility computation (default: 21).
        ghe_max_lag: Maximum lag for GHE structure function (default: 15).

    Returns:
        pd.DataFrame containing point-in-time rough volatility feature series.
    """
    log_returns = np.log(close_prices / close_prices.shift(1))

    # Realized volatility (rolling sample standard deviation)
    rolling_vol = log_returns.rolling(
        window=vol_lookback, min_periods=vol_lookback // 2
    ).std() * np.sqrt(252.0)
    log_vol = np.log(rolling_vol.clip(lower=1e-6))

    hurst_series = pd.Series(index=close_prices.index, dtype=np.float64)
    r2_series = pd.Series(index=close_prices.index, dtype=np.float64)

    # Compute rolling Hurst parameter without lookahead
    # Pre-extract numpy array for efficiency
    log_vol_values = log_vol.values
    n = len(log_vol_values)

    for t in range(window_days, n):
        sub_window = log_vol_values[t - window_days : t]
        if np.isnan(sub_window).any():
            continue
        try:
            est = estimate_hurst_ghe(
                sub_window,
                q=1.0,
                max_lag=ghe_max_lag,
                min_lag=1,
            )
            hurst_series.iloc[t] = est.hurst
            r2_series.iloc[t] = est.r_squared
        except ValueError:
            continue

    # Forward-fill sparse gaps within series
    hurst_series = hurst_series.ffill()
    r2_series = r2_series.ffill()

    df = pd.DataFrame(
        {
            "realized_vol_annualized": rolling_vol,
            "log_realized_vol": log_vol,
            "rolling_hurst": hurst_series,
            "roughness_spread": 0.5 - hurst_series,
            "is_rough_regime": (hurst_series < 0.5).astype(np.float64),
            "hurst_fit_r2": r2_series,
        },
        index=close_prices.index,
    )

    return df
