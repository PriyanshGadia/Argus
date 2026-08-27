"""Fractional Kelly Criterion sizing with meta-label confidence gating.

Based on J. L. Kelly (1956), 'A New Interpretation of Information Rate', and
Marcos López de Prado (2018), 'Advances in Financial Machine Learning', Chapter 10.

Computes optimal position sizing $f^*$ while dampening leverage via fractional Kelly (e.g. half-Kelly)
and gating by meta-model trade probability $P(Y=1)$.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd


class KellyAllocation(NamedTuple):
    """Result of Kelly sizing calculation."""

    raw_kelly: float
    fractional_kelly: float
    gated_position: float
    win_rate: float
    win_loss_ratio: float


def compute_kelly_fraction(
    p_win: float,
    win_loss_ratio: float,
    fraction: float = 0.5,
    max_leverage: float = 1.0,
) -> float:
    """Compute the Kelly fraction f* = (p * b - q) / b.

    Args:
        p_win: Probability of winning trade (p).
        win_loss_ratio: Ratio of average win to average loss (b = W / L).
        fraction: Kelly multiplier (0.5 for Half-Kelly, 0.25 for Quarter-Kelly).
        max_leverage: Cap on maximum allowed allocation.

    Returns:
        Fractional position size in [0, max_leverage].
    """
    if win_loss_ratio <= 0:
        return 0.0

    q_loss = 1.0 - p_win
    raw_kelly = (p_win * win_loss_ratio - q_loss) / win_loss_ratio

    if raw_kelly <= 0:
        return 0.0

    sized = raw_kelly * fraction
    return float(min(sized, max_leverage))


def compute_meta_gated_kelly(
    meta_probability: float | pd.Series | np.ndarray,
    expected_profit: float = 0.02,
    expected_loss: float = 0.01,
    kelly_fraction: float = 0.5,
    prob_threshold: float = 0.5,
    max_position: float = 1.0,
) -> float | np.ndarray:
    """Compute position size modulated by the secondary (meta) model's probability.

    If meta_probability < prob_threshold, allocation is 0 (trade rejected).
    Otherwise, allocation scales with Kelly leverage and meta-model confidence.

    Args:
        meta_probability: Probability of profitable trade from meta-model P(Y=1 | X).
        expected_profit: Expected gain on winning trade (W).
        expected_loss: Expected loss on losing trade (L).
        kelly_fraction: Fractional Kelly dampener (default 0.5 = Half Kelly).
        prob_threshold: Minimum probability required to execute trade.
        max_position: Maximum allowable position size.

    Returns:
        Position size(s) between 0.0 and max_position.
    """
    b = expected_profit / max(expected_loss, 1e-6)

    probs = np.asarray(meta_probability, dtype=float)
    is_scalar = probs.ndim == 0

    if is_scalar:
        p = float(probs)
        if p < prob_threshold:
            return 0.0
        q = 1.0 - p
        raw_k = (p * b - q) / b
        if raw_k <= 0:
            return 0.0
        return float(min(raw_k * kelly_fraction, max_position))

    # Vectorized
    q_arr = 1.0 - probs
    raw_k_arr = (probs * b - q_arr) / b
    gated = np.where((probs >= prob_threshold) & (raw_k_arr > 0), raw_k_arr * kelly_fraction, 0.0)
    capped = np.clip(gated, 0.0, max_position)
    return capped
