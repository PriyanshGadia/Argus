"""Optimal Trade Execution and High-Frequency Market Making Simulator.

Implements canonical institutional execution algorithms:
1. Almgren-Chriss (2000) Optimal Execution Framework:
   "Optimal Execution of Portfolio Transactions", Journal of Risk, 3(2), 5-39.
   Balances temporary market impact (liquidity premium) and permanent market impact against
   inventory price risk (volatility exposure) via calculus of variations / dynamic programming.

2. Avellaneda-Stoikov (2008) High-Frequency Inventory Control:
   "High-Frequency Trading in a Limit Order Book", Quantitative Finance, 8(3), 217-224.
   Computes the optimal reservation (indifference) price and asymmetric bid/ask quotes
   for market makers managing non-zero inventory risk.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd


class AlmgrenChrissTrajectory(NamedTuple):
    """Result of Almgren-Chriss optimal trade scheduling."""

    time_grid: np.ndarray  # Timesteps t_0, ..., t_N
    holdings_trajectory: np.ndarray  # Asset units x_0, ..., x_N
    trades_per_interval: np.ndarray  # Units executed per interval n_1, ..., n_N
    trade_rates: np.ndarray  # Trading velocity v_k = n_k / tau
    expected_shortfall: float  # Expected implementation cost E[IS] ($)
    variance_shortfall: float  # Cost variance V[IS] ($^2$)
    half_life: float  # Trading urgency half-life (t_{1/2} = ln(2) / kappa)


class AvellanedaStoikovQuote(NamedTuple):
    """Reservation price and optimal quotes for market making."""

    mid_price: float
    inventory: float  # Current units held q
    reservation_price: float  # r(s, q, t)
    optimal_bid: float  # r^b
    optimal_ask: float  # r^a
    bid_spread: float  # delta^b = s - r^b
    ask_spread: float  # delta^a = r^a - s
    total_spread: float  # s = delta^a + delta^b


def compute_almgren_chriss_schedule(
    total_shares: float,
    total_time_hours: float = 1.0,
    n_intervals: int = 20,
    daily_volatility: float = 0.02,
    initial_price: float = 100.0,
    temporary_impact_eta: float = 2.5e-6,
    permanent_impact_gamma: float = 2.5e-7,
    risk_aversion_lambda: float = 1e-5,
) -> AlmgrenChrissTrajectory:
    r"""Compute closed-form Almgren-Chriss optimal execution schedule.

    Mathematical Solution:
    Given total inventory $X_0$, horizon $T$, and interval $\tau = T/N$:
    $$\kappa = \frac{1}{\tau} \operatorname{arccosh}\left( \frac{\tau^2 \lambda \sigma^2}{2 \eta} + 1 \right) \approx \sqrt{\frac{\lambda \sigma^2}{\eta}}$$

    The optimal holding trajectory is:
    $$x_j = \frac{\sinh(\kappa (T - t_j))}{\sinh(\kappa T)} X_0, \quad j=0, \dots, N$$

    The trade size in interval $j$ is:
    $$n_j = x_{j-1} - x_j$$

    Args:
        total_shares: Total units to execute $X_0$ (positive for liquidation, negative for acquisition).
        total_time_hours: Execution horizon $T$ in hours (e.g. 1.0 = 1 hour, 6.5 = full trading day).
        n_intervals: Number of discrete trading intervals $N$.
        daily_volatility: Daily price volatility $\sigma_{\text{daily}}$ (fraction).
        initial_price: Starting asset price $S_0$.
        temporary_impact_eta: Linear temporary market impact parameter $\eta$.
        permanent_impact_gamma: Linear permanent market impact parameter $\gamma$.
        risk_aversion_lambda: Trader risk aversion coefficient $\lambda$.

    Returns:
        AlmgrenChrissTrajectory namedtuple.
    """
    if n_intervals < 2:
        raise ValueError("n_intervals must be >= 2")

    total_time_days = total_time_hours / 6.5  # Standard trading day = 6.5 hours
    tau = total_time_days / n_intervals  # Time step in days
    time_grid = np.linspace(0, total_time_days, n_intervals + 1)

    # Dollar volatility per day sigma = S_0 * sigma_pct
    sigma = initial_price * daily_volatility

    # Urgency parameter kappa
    arg = (tau**2 * risk_aversion_lambda * sigma**2) / (2.0 * temporary_impact_eta) + 1.0
    kappa = float(np.arccosh(np.clip(arg, 1.0 + 1e-12, 1e6)) / tau)

    # Optimal holdings trajectory x_j
    sinh_kappa_t = np.sinh(kappa * total_time_days)
    if sinh_kappa_t > 1e12 or np.isinf(sinh_kappa_t):
        # Fallback to pure exponential decay if kappa * T is large
        x_trajectory = total_shares * np.exp(-kappa * time_grid)
        x_trajectory[-1] = 0.0
    else:
        x_trajectory = (
            total_shares * np.sinh(kappa * (total_time_days - time_grid)) / (sinh_kappa_t + 1e-12)
        )
        x_trajectory[-1] = 0.0

    # Trades per interval n_k
    n_trades = x_trajectory[:-1] - x_trajectory[1:]
    trade_rates = n_trades / tau

    # Expected Cost: E[IS] = 1/2 * gamma * X_0^2 + eta * sum(n_k^2 / tau)
    perm_cost = 0.5 * permanent_impact_gamma * (total_shares**2)
    temp_cost = float(temporary_impact_eta * np.sum((n_trades**2) / tau))
    expected_shortfall = perm_cost + temp_cost

    # Variance: V[IS] = sigma^2 * sum(tau * x_k^2)
    variance_shortfall = float((sigma**2) * tau * np.sum(x_trajectory[1:] ** 2))

    # Urgency Half-Life
    half_life = float(np.log(2.0) / kappa) if kappa > 1e-8 else total_time_days

    return AlmgrenChrissTrajectory(
        time_grid=time_grid,
        holdings_trajectory=x_trajectory,
        trades_per_interval=n_trades,
        trade_rates=trade_rates,
        expected_shortfall=expected_shortfall,
        variance_shortfall=variance_shortfall,
        half_life=half_life,
    )


def compute_avellaneda_stoikov_quotes(
    mid_price: float,
    current_inventory: float,
    time_to_horizon_hours: float = 1.0,
    daily_volatility: float = 0.02,
    risk_aversion_gamma: float = 0.1,
    order_intensity_kappa: float = 1.5,
) -> AvellanedaStoikovQuote:
    r"""Compute Avellaneda-Stoikov optimal reservation price and limit order quotes.

    Mathematical Formulation:
    1. Reservation (indifference) price:
       $$r(s, q, t) = s - q \gamma \sigma^2 (T - t)$$

    2. Total optimal bid-ask spread:
       $$s^*(t) = \gamma \sigma^2 (T - t) + \frac{2}{\gamma} \ln\left(1 + \frac{\gamma}{\kappa}\right)$$

    3. Optimal Bid and Ask prices:
       $$r^a = r(s, q, t) + \frac{s^*(t)}{2} + \frac{1}{2}(s - r(s, q, t))$$
       $$r^b = r(s, q, t) - \frac{s^*(t)}{2} + \frac{1}{2}(s - r(s, q, t))$$

    Args:
        mid_price: Current reference market price $S_t$.
        current_inventory: Number of units currently held $q$ (positive for long inventory, negative for short).
        time_to_horizon_hours: Time remaining until end of session $T - t$ in hours.
        daily_volatility: Annualized or daily asset volatility $\sigma$.
        risk_aversion_gamma: Market maker risk aversion parameter $\gamma$.
        order_intensity_kappa: Order book liquidity intensity parameter $\kappa$.

    Returns:
        AvellanedaStoikovQuote namedtuple.
    """
    time_days = max(1e-4, time_to_horizon_hours / 6.5)
    sigma_dollar = mid_price * daily_volatility

    # 1. Reservation price
    res_price = mid_price - current_inventory * risk_aversion_gamma * (sigma_dollar**2) * time_days

    # 2. Spread component
    spread_component = (2.0 / risk_aversion_gamma) * np.log(
        1.0 + risk_aversion_gamma / order_intensity_kappa
    )
    total_spread = float(risk_aversion_gamma * (sigma_dollar**2) * time_days + spread_component)

    half_spread = total_spread / 2.0
    skew = 0.5 * (mid_price - res_price)

    optimal_ask = float(res_price + half_spread + skew)
    optimal_bid = float(res_price - half_spread - skew)

    bid_spread = float(mid_price - optimal_bid)
    ask_spread = float(optimal_ask - mid_price)

    return AvellanedaStoikovQuote(
        mid_price=mid_price,
        inventory=current_inventory,
        reservation_price=float(res_price),
        optimal_bid=optimal_bid,
        optimal_ask=optimal_ask,
        bid_spread=bid_spread,
        ask_spread=ask_spread,
        total_spread=total_spread,
    )


def simulate_execution_shortfall(
    price_series: pd.Series,
    target_shares: float,
    eta: float = 2.5e-6,
    gamma: float = 2.5e-7,
    lambda_risk: float = 1e-5,
) -> dict[str, float]:
    """Simulate realistic historical Implementation Shortfall on an asset price path.

    Args:
        price_series: Intraday/daily price series over the execution window.
        target_shares: Total shares to trade.
        eta: Temporary impact coefficient.
        gamma: Permanent impact coefficient.
        lambda_risk: Trader risk aversion.

    Returns:
        Dictionary with realized arrival price, average execution price, and shortfall metrics.
    """
    n_steps = len(price_series)
    if n_steps < 2:
        raise ValueError("Price series must contain at least 2 points.")

    s_0 = float(price_series.iloc[0])
    returns = price_series.pct_change().dropna()
    vol = float(returns.std(ddof=1)) if len(returns) > 1 else 0.01

    schedule = compute_almgren_chriss_schedule(
        total_shares=target_shares,
        total_time_hours=1.0,
        n_intervals=n_steps - 1,
        daily_volatility=vol,
        initial_price=s_0,
        temporary_impact_eta=eta,
        permanent_impact_gamma=gamma,
        risk_aversion_lambda=lambda_risk,
    )

    trades = schedule.trades_per_interval
    realized_prices = []

    for k, trade in enumerate(trades):
        market_p = float(price_series.iloc[k + 1])
        # Slippage: temporary impact + permanent drift
        temp_impact = eta * (trade / (1.0 / (n_steps - 1)))
        exec_p = market_p + (temp_impact if target_shares > 0 else -temp_impact)
        realized_prices.append(exec_p)

    weights = np.abs(trades) / (np.sum(np.abs(trades)) + 1e-12)
    avg_exec_p = float(np.sum(weights * np.array(realized_prices)))
    shortfall_bps = float(abs(avg_exec_p - s_0) / s_0 * 10000.0)

    return {
        "arrival_price": s_0,
        "average_execution_price": avg_exec_p,
        "implementation_shortfall_bps": shortfall_bps,
        "expected_shortfall_dollars": schedule.expected_shortfall,
        "urgency_half_life": schedule.half_life,
    }
