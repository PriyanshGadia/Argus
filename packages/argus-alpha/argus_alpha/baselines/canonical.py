"""Canonical textbook quantitative finance baselines for harness calibration.

Implements classic non-ML benchmark anomalies:
1. Cross-Sectional Price Momentum (12-1M) (Jegadeesh & Titman 1993)
2. Short-Term Mean Reversion (5-Day Reversal) (Lehmann 1990)
3. Idiosyncratic Low-Volatility Anomaly (Baker, Bradley & Wurgler 2011)

These textbook factors serve as control experiments to verify whether the
backtest harness (friction, transaction costs, rebalancing mechanics) is
accurately calibrated before evaluating complex machine learning models.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd


class CanonicalStrategyResult(NamedTuple):
    """Result from evaluating a canonical textbook strategy."""

    strategy_name: str
    daily_returns: pd.Series
    weights_df: pd.DataFrame
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float


def backtest_cross_sectional_momentum(
    close_prices: pd.DataFrame,
    lookback_long: int = 252,
    skip_recent: int = 21,
    quantile: float = 0.20,
    friction_bps: float = 5.0,
) -> CanonicalStrategyResult:
    """Evaluate 12-1M Cross-Sectional Price Momentum (Jegadeesh & Titman 1993).

    Ranks assets by returns from t-252 to t-21, going long top quantile and short bottom quantile.

    Args:
        close_prices: DataFrame of asset close prices with DatetimeIndex.
        lookback_long: Long-term momentum lookback (default 252 days = 12 months).
        skip_recent: Recent reversal skip window (default 21 days = 1 month).
        quantile: Top/bottom fraction of assets to trade (default 0.20 = quintiles).
        friction_bps: Transaction cost per rebalance in basis points.

    Returns:
        CanonicalStrategyResult tuple.
    """
    # 1. Past 12-1M return
    past_prices_start = close_prices.shift(lookback_long)
    past_prices_end = close_prices.shift(skip_recent)
    momentum_returns = past_prices_end / past_prices_start - 1.0

    # 2. Forward single-day returns
    forward_rets = close_prices.pct_change(1).shift(-1)

    weights_dict: dict[pd.Timestamp, np.ndarray] = {}
    daily_pnls: dict[pd.Timestamp, float] = {}

    n_assets = len(close_prices.columns)
    valid_dates = momentum_returns.dropna().index[:-1]

    prev_weights = np.zeros(n_assets)
    cost_factor = friction_bps / 10000.0

    for dt in valid_dates:
        mom_row = momentum_returns.loc[dt]
        fwd_row = forward_rets.loc[dt]

        if mom_row.isna().sum() > (n_assets // 2):
            continue

        # Rank cross-section
        ranks = mom_row.rank(pct=True)
        w = np.zeros(n_assets)
        long_mask = ranks >= (1.0 - quantile)
        short_mask = ranks <= quantile

        n_long = int(np.sum(long_mask))
        n_short = int(np.sum(short_mask))

        if n_long > 0 and n_short > 0:
            w[long_mask] = 0.5 / n_long
            w[short_mask] = -0.5 / n_short
        elif n_long > 0:
            w[long_mask] = 1.0 / n_long
        elif n_short > 0:
            w[short_mask] = -1.0 / n_short

        # Turnover cost
        turnover = float(np.sum(np.abs(w - prev_weights)))
        cost = turnover * cost_factor

        # PnL
        gross_pnl = float(np.nansum(w * fwd_row.values))
        net_pnl = gross_pnl - cost

        daily_pnls[dt] = net_pnl
        weights_dict[dt] = w
        prev_weights = w

    pnl_series = pd.Series(daily_pnls)
    w_df = pd.DataFrame(weights_dict, index=close_prices.columns).T

    ann_ret = float(pnl_series.mean() * 252)
    ann_vol = float(pnl_series.std(ddof=1) * np.sqrt(252)) if len(pnl_series) > 1 else 0.0
    sr = (ann_ret - 0.05) / ann_vol if ann_vol > 0 else 0.0

    cum = np.cumprod(1 + pnl_series.values)
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.min((cum - peak) / peak)) if len(cum) > 0 else 0.0

    return CanonicalStrategyResult(
        strategy_name="12-1M Cross-Sectional Momentum",
        daily_returns=pnl_series,
        weights_df=w_df,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=sr,
        max_drawdown=max_dd,
    )


def backtest_short_term_reversal(
    close_prices: pd.DataFrame,
    lookback_days: int = 5,
    quantile: float = 0.20,
    friction_bps: float = 5.0,
) -> CanonicalStrategyResult:
    """Evaluate 5-Day Short-Term Mean Reversion (Lehmann 1990).

    Ranks assets by past 5-day return, going long top losers and short top winners.

    Args:
        close_prices: DataFrame of asset close prices.
        lookback_days: Reversal lookback in trading days (default 5).
        quantile: Top/bottom fraction of assets.
        friction_bps: Transaction cost per rebalance in basis points.

    Returns:
        CanonicalStrategyResult tuple.
    """
    past_returns = close_prices / close_prices.shift(lookback_days) - 1.0
    forward_rets = close_prices.pct_change(1).shift(-1)

    weights_dict: dict[pd.Timestamp, np.ndarray] = {}
    daily_pnls: dict[pd.Timestamp, float] = {}

    n_assets = len(close_prices.columns)
    valid_dates = past_returns.dropna().index[:-1]

    prev_weights = np.zeros(n_assets)
    cost_factor = friction_bps / 10000.0

    for dt in valid_dates:
        ret_row = past_returns.loc[dt]
        fwd_row = forward_rets.loc[dt]

        if ret_row.isna().sum() > (n_assets // 2):
            continue

        # Contrarian ranks: long bottom performers, short top performers
        ranks = ret_row.rank(pct=True)
        w = np.zeros(n_assets)
        long_mask = ranks <= quantile  # Long losers
        short_mask = ranks >= (1.0 - quantile)  # Short winners

        n_long = int(np.sum(long_mask))
        n_short = int(np.sum(short_mask))

        if n_long > 0 and n_short > 0:
            w[long_mask] = 0.5 / n_long
            w[short_mask] = -0.5 / n_short
        elif n_long > 0:
            w[long_mask] = 1.0 / n_long
        elif n_short > 0:
            w[short_mask] = -1.0 / n_short

        turnover = float(np.sum(np.abs(w - prev_weights)))
        cost = turnover * cost_factor

        gross_pnl = float(np.nansum(w * fwd_row.values))
        net_pnl = gross_pnl - cost

        daily_pnls[dt] = net_pnl
        weights_dict[dt] = w
        prev_weights = w

    pnl_series = pd.Series(daily_pnls)
    w_df = pd.DataFrame(weights_dict, index=close_prices.columns).T

    ann_ret = float(pnl_series.mean() * 252)
    ann_vol = float(pnl_series.std(ddof=1) * np.sqrt(252)) if len(pnl_series) > 1 else 0.0
    sr = (ann_ret - 0.05) / ann_vol if ann_vol > 0 else 0.0

    cum = np.cumprod(1 + pnl_series.values)
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.min((cum - peak) / peak)) if len(cum) > 0 else 0.0

    return CanonicalStrategyResult(
        strategy_name="5-Day Short-Term Reversal",
        daily_returns=pnl_series,
        weights_df=w_df,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=sr,
        max_drawdown=max_dd,
    )


def backtest_low_volatility_anomaly(
    close_prices: pd.DataFrame,
    vol_lookback: int = 60,
    quantile: float = 0.20,
    friction_bps: float = 5.0,
) -> CanonicalStrategyResult:
    """Evaluate Low-Volatility Anomaly (Baker et al. 2011).

    Ranks assets by 60-day realized volatility, going long lowest volatility and short highest volatility.

    Args:
        close_prices: DataFrame of asset close prices.
        vol_lookback: Realized volatility estimation window.
        quantile: Top/bottom fraction of assets.
        friction_bps: Transaction cost per rebalance in basis points.

    Returns:
        CanonicalStrategyResult tuple.
    """
    daily_rets = close_prices.pct_change()
    rolling_vol = daily_rets.rolling(vol_lookback).std() * np.sqrt(252)
    forward_rets = close_prices.pct_change(1).shift(-1)

    weights_dict: dict[pd.Timestamp, np.ndarray] = {}
    daily_pnls: dict[pd.Timestamp, float] = {}

    n_assets = len(close_prices.columns)
    valid_dates = rolling_vol.dropna().index[:-1]

    prev_weights = np.zeros(n_assets)
    cost_factor = friction_bps / 10000.0

    for dt in valid_dates:
        vol_row = rolling_vol.loc[dt]
        fwd_row = forward_rets.loc[dt]

        if vol_row.isna().sum() > (n_assets // 2):
            continue

        ranks = vol_row.rank(pct=True)
        w = np.zeros(n_assets)
        long_mask = ranks <= quantile  # Long lowest volatility
        short_mask = ranks >= (1.0 - quantile)  # Short highest volatility

        n_long = int(np.sum(long_mask))
        n_short = int(np.sum(short_mask))

        if n_long > 0 and n_short > 0:
            w[long_mask] = 0.5 / n_long
            w[short_mask] = -0.5 / n_short
        elif n_long > 0:
            w[long_mask] = 1.0 / n_long
        elif n_short > 0:
            w[short_mask] = -1.0 / n_short

        turnover = float(np.sum(np.abs(w - prev_weights)))
        cost = turnover * cost_factor

        gross_pnl = float(np.nansum(w * fwd_row.values))
        net_pnl = gross_pnl - cost

        daily_pnls[dt] = net_pnl
        weights_dict[dt] = w
        prev_weights = w

    pnl_series = pd.Series(daily_pnls)
    w_df = pd.DataFrame(weights_dict, index=close_prices.columns).T

    ann_ret = float(pnl_series.mean() * 252)
    ann_vol = float(pnl_series.std(ddof=1) * np.sqrt(252)) if len(pnl_series) > 1 else 0.0
    sr = (ann_ret - 0.05) / ann_vol if ann_vol > 0 else 0.0

    cum = np.cumprod(1 + pnl_series.values)
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.min((cum - peak) / peak)) if len(cum) > 0 else 0.0

    return CanonicalStrategyResult(
        strategy_name="Low-Volatility Anomaly (60D)",
        daily_returns=pnl_series,
        weights_df=w_df,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=sr,
        max_drawdown=max_dd,
    )
