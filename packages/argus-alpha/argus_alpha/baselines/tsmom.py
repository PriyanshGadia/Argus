"""AQR Time Series Momentum (TSMOM) baseline strategy.

Based on Moskowitz, Ooi, Pedersen (2012), 'Time Series Momentum', Journal of Financial Economics.
Standard institutional baseline for trend-following and momentum strategies.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd


class TSMOMResult(NamedTuple):
    """Result of TSMOM strategy backtest."""

    strategy_returns: pd.Series
    positions: pd.Series
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float


def calculate_tsmom_signals(
    prices: pd.Series,
    lookback_periods: int = 252,
    vol_lookback: int = 60,
    target_volatility: float = 0.15,
) -> pd.DataFrame:
    """Compute standard AQR Time Series Momentum positions with ex-ante volatility scaling.

    Position sizing rule:
    w_t = sign(P_t / P_{t-lookback} - 1) * (target_vol / (sigma_t * sqrt(252)))

    Args:
        prices: Historical price series with DatetimeIndex.
        lookback_periods: Momentum evaluation horizon in trading days (default 252 = 12 months).
        vol_lookback: Rolling window for historical volatility scaling.
        target_volatility: Annualized target volatility (e.g. 0.15 = 15%).

    Returns:
        DataFrame with columns ['momentum_ret', 'signal', 'realized_vol', 'position'].
    """
    # 1. Past return over lookback
    past_returns = prices / prices.shift(lookback_periods) - 1.0

    # 2. Discrete directional signal in {-1, +1}
    signals = np.sign(past_returns)
    signals = signals.replace(0, 1)  # Default long on zero

    # 3. Ex-ante daily volatility
    daily_returns = prices.pct_change()
    rolling_vol = daily_returns.rolling(window=vol_lookback, min_periods=20).std()
    annualized_vol = rolling_vol * np.sqrt(252)

    # 4. Volatility-scaled position weights
    # Position: w_t = signal * min(target_vol / ann_vol, max_leverage)
    scale_factor = target_volatility / np.maximum(annualized_vol, 0.02)
    positions = signals * np.clip(scale_factor, 0.0, 2.0)

    df = pd.DataFrame(
        {
            "momentum_ret": past_returns,
            "signal": signals,
            "annualized_vol": annualized_vol,
            "position": positions,
        },
        index=prices.index,
    )
    return df


def backtest_tsmom(
    prices: pd.Series,
    lookback_periods: int = 252,
    vol_lookback: int = 60,
    target_volatility: float = 0.15,
    transaction_cost_bps: float = 5.0,
) -> TSMOMResult:
    """Run a full out-of-sample backtest of the AQR TSMOM baseline.

    Args:
        prices: Price series.
        lookback_periods: Momentum lookback.
        vol_lookback: Volatility estimation window.
        target_volatility: Annualized target volatility.
        transaction_cost_bps: Transaction costs in basis points (5 bps = 0.05%).

    Returns:
        TSMOMResult containing strategy equity returns and risk metrics.
    """
    df = calculate_tsmom_signals(
        prices=prices,
        lookback_periods=lookback_periods,
        vol_lookback=vol_lookback,
        target_volatility=target_volatility,
    )

    # Shift position by 1 day to prevent lookahead bias (trade at t executes for t+1 return)
    pos = df["position"].shift(1)
    fwd_ret = prices.pct_change()

    # Position turnover and trading costs
    turnover = (pos - pos.shift(1)).abs().fillna(0)
    cost = turnover * (transaction_cost_bps / 10000.0)

    # Gross & net strategy return
    gross_returns = pos * fwd_ret
    net_returns = gross_returns - cost
    net_returns = net_returns.dropna()

    if len(net_returns) < 30:
        return TSMOMResult(
            strategy_returns=net_returns,
            positions=pos,
            annualized_return=0.0,
            annualized_volatility=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
        )

    # Performance analytics
    mean_ret = float(net_returns.mean()) * 252.0
    vol = float(net_returns.std(ddof=1)) * np.sqrt(252.0)
    sr = mean_ret / vol if vol > 0 else 0.0

    # Drawdown
    cumulative = (1.0 + net_returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_dd = float(drawdown.min())

    return TSMOMResult(
        strategy_returns=net_returns,
        positions=pos,
        annualized_return=mean_ret,
        annualized_volatility=vol,
        sharpe_ratio=sr,
        max_drawdown=max_dd,
    )
