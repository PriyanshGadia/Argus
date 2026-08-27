"""Triple-barrier labeling and meta-labeling for financial machine learning.

Based on Marcos López de Prado (2018), 'Advances in Financial Machine Learning', Chapter 3.
Replaces fixed-horizon return labeling with path-dependent, volatility-adjusted barrier touches
(upper profit-take, lower stop-loss, and vertical holding-period limits).
"""

from typing import NamedTuple

import numpy as np
import pandas as pd


class TripleBarrierResult(NamedTuple):
    """Result of triple-barrier labeling."""

    events: pd.DataFrame
    labels: pd.Series
    returns: pd.Series


def get_daily_volatility(close: pd.Series, span: int = 100) -> pd.Series:
    """Compute rolling exponential standard deviation of returns.

    Args:
        close: Closing prices indexed by timestamp.
        span: Exponential moving window span (default 100 periods).

    Returns:
        Series of daily volatility (sigma_t).
    """
    rets = close.pct_change()
    vol = rets.ewm(span=span, min_periods=2).std()
    return vol


def add_vertical_barrier(
    timestamps: pd.DatetimeIndex,
    close: pd.Series,
    holding_period: pd.Timedelta = pd.Timedelta(days=5),
) -> pd.Series:
    """Add a vertical barrier (time-based exit limit) for each event timestamp.

    Args:
        timestamps: Event timestamps (when trading decisions are considered).
        close: Price series.
        holding_period: Maximum allowed holding duration before timeout.

    Returns:
        Series mapping event timestamp -> expiration timestamp.
    """
    t1 = close.index.searchsorted(
        timestamps + pd.to_timedelta(holding_period.total_seconds(), unit="s")
    )
    t1 = t1[t1 < close.shape[0]]
    return pd.Series(close.index[t1], index=timestamps[: t1.shape[0]])


def apply_triple_barrier(
    close: pd.Series,
    events: pd.DataFrame,
    pt_sl: tuple[float, float] = (1.0, 1.0),
    min_ret: float = 0.005,
) -> pd.DataFrame:
    """Evaluate path of prices between event time and vertical barrier t1.

    Records the first barrier touched:
    - Upper barrier: price >= entry_price * (1 + target * pt)
    - Lower barrier: price <= entry_price * (1 - target * sl)
    - Vertical barrier: time reaches t1

    Args:
        close: Series of asset prices.
        events: DataFrame with index=event_time, columns=['t1', 'target'] (volatility target).
        pt_sl: Tuple (profit_take_factor, stop_loss_factor).
        min_ret: Minimum target return required to consider the event.

    Returns:
        DataFrame with columns ['touch_time', 'target_ret', 'barrier_type'].
    """
    out = events[["t1"]].copy(deep=True)
    pt = pt_sl[0]
    sl = pt_sl[1]

    # Filter by minimum return
    target = events["target"]
    target = target[target > min_ret]

    touch_times = []
    barrier_types = []
    realized_rets = []

    for loc, t1 in out["t1"].items():
        if loc not in target.index:
            touch_times.append(pd.NaT)
            barrier_types.append("none")
            realized_rets.append(0.0)
            continue

        price_path = close.loc[loc:t1]
        if len(price_path) <= 1:
            touch_times.append(t1)
            barrier_types.append("vertical")
            realized_rets.append(0.0)
            continue

        entry_price = price_path.iloc[0]
        returns = price_path / entry_price - 1.0

        trgt = target.loc[loc]
        upper_barrier = pt * trgt if pt > 0 else np.inf
        lower_barrier = -sl * trgt if sl > 0 else -np.inf

        # Find touch indices
        pt_touch = returns[returns >= upper_barrier].index
        sl_touch = returns[returns <= lower_barrier].index

        first_pt = pt_touch[0] if len(pt_touch) > 0 else None
        first_sl = sl_touch[0] if len(sl_touch) > 0 else None

        # Determine which happened first
        if first_pt and first_sl:
            if first_pt < first_sl:
                touch_times.append(first_pt)
                barrier_types.append("profit_take")
                realized_rets.append(returns.loc[first_pt])
            else:
                touch_times.append(first_sl)
                barrier_types.append("stop_loss")
                realized_rets.append(returns.loc[first_sl])
        elif first_pt:
            touch_times.append(first_pt)
            barrier_types.append("profit_take")
            realized_rets.append(returns.loc[first_pt])
        elif first_sl:
            touch_times.append(first_sl)
            barrier_types.append("stop_loss")
            realized_rets.append(returns.loc[first_sl])
        else:
            # Vertical barrier (timeout)
            touch_times.append(t1)
            barrier_types.append("vertical")
            realized_rets.append(returns.iloc[-1])

    out["touch_time"] = touch_times
    out["barrier_type"] = barrier_types
    out["ret"] = realized_rets
    return out


def get_triple_barrier_labels(
    close: pd.Series,
    holding_period: pd.Timedelta = pd.Timedelta(days=5),
    pt_sl: tuple[float, float] = (1.0, 1.0),
    vol_span: int = 100,
    min_ret: float = 0.002,
) -> TripleBarrierResult:
    """Full pipeline for generating standard triple-barrier labels.

    Label encoding:
    +1: Touched upper profit-take barrier first (or positive return on vertical exit)
    -1: Touched lower stop-loss barrier first (or negative return on vertical exit)
     0: Return below min_ret or flat at vertical barrier.

    Args:
        close: Price series with DatetimeIndex.
        holding_period: Maximum holding period.
        pt_sl: (profit_take_factor, stop_loss_factor) multiplier on volatility.
        vol_span: Volatility estimation window.
        min_ret: Minimum required return.

    Returns:
        TripleBarrierResult containing events, categorical labels (-1, 0, 1), and returns.
    """
    vol = get_daily_volatility(close, span=vol_span)
    t1 = add_vertical_barrier(close.index, close, holding_period=holding_period)

    events = pd.DataFrame({"t1": t1, "target": vol.loc[t1.index]}).dropna()
    barriers = apply_triple_barrier(close, events, pt_sl=pt_sl, min_ret=min_ret)

    # Classify labels
    labels = pd.Series(0, index=barriers.index, name="label")
    labels[barriers["barrier_type"] == "profit_take"] = 1
    labels[barriers["barrier_type"] == "stop_loss"] = -1

    # For vertical barriers, assign based on return sign if above min_ret
    vert_mask = (barriers["barrier_type"] == "vertical") & (barriers["ret"].abs() >= min_ret)
    labels[vert_mask] = np.sign(barriers.loc[vert_mask, "ret"]).astype(int)

    return TripleBarrierResult(
        events=barriers,
        labels=labels,
        returns=barriers["ret"],
    )


def apply_meta_labeling(
    primary_side: pd.Series,
    realized_returns: pd.Series,
    min_ret: float = 0.0,
) -> pd.Series:
    """Generate binary meta-labels (0 or 1) for trade execution filtering.

    The primary model outputs the trading direction (side: +1 for long, -1 for short).
    The meta-model determines whether to act on that signal (size > 0):
    - y = 1 if (primary_side * realized_return) > min_ret (trade was profitable)
    - y = 0 otherwise (trade was unprofitable or neutral)

    Meta-labeling eliminates false positives and enables fractional Kelly sizing.

    Args:
        primary_side: Series of primary model trade directions (+1, -1, 0).
        realized_returns: Actual trade returns over the barrier window.
        min_ret: Minimum profit threshold.

    Returns:
        Binary meta-label Series (1 for take trade, 0 for discard).
    """
    common_idx = primary_side.index.intersection(realized_returns.index)
    side = primary_side.loc[common_idx]
    ret = realized_returns.loc[common_idx]

    trade_pnl = side * ret
    meta_labels = (trade_pnl > min_ret).astype(int)
    meta_labels.name = "meta_label"
    return meta_labels
