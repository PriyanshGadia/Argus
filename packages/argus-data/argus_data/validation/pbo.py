"""Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric Cross-Validation (CSCV).

Based on Bailey, Borwein, López de Prado, Zhu (2015), 'The Probability of Back-Test
Overfitting', Journal of Computational Finance.

Measures the probability that the best in-sample strategy performs below median out-of-sample.
PBO < 0.3 indicates low overfitting risk; PBO > 0.5 indicates severe overfitting.
"""

from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata


class PBOResult(NamedTuple):
    """Result of Probability of Backtest Overfitting (PBO) calculation."""

    pbo: float
    is_oos_correlation: float
    rank_logits: np.ndarray
    percentile_ranks: np.ndarray
    expected_is_sharpe: float
    expected_oos_sharpe: float
    sharpe_degradation: float
    n_combinations: int
    n_strategies: int


def _compute_sharpe_columns(matrix: np.ndarray) -> np.ndarray:
    """Compute Sharpe ratio for each column in a returns matrix.

    Args:
        matrix: 2D array of shape (T, N).

    Returns:
        1D array of length N containing Sharpe ratios.
    """
    means = np.mean(matrix, axis=0)
    stds = np.std(matrix, axis=0, ddof=1)
    # Avoid zero division
    stds[stds == 0] = np.nan
    return means / stds


def probability_of_backtest_overfitting(
    returns_matrix: pd.DataFrame | np.ndarray,
    n_slices: int = 16,
    max_combinations: int = 1000,
) -> PBOResult:
    """Calculate the Probability of Backtest Overfitting (PBO) using CSCV.

    Args:
        returns_matrix: (T, N) matrix or DataFrame of returns for N candidate strategies
                        over T chronological time periods.
        n_slices: Number of contiguous partitions S to split T into (must be even, e.g. 8, 16).
        max_combinations: Maximum number of combinations to sample if C(S, S/2) is very large.

    Returns:
        PBOResult containing PBO value in [0, 1], rank distribution, and performance degradation.
    """
    matrix = np.asarray(returns_matrix)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)

    t_samples, n_strategies = matrix.shape

    if n_strategies < 2:
        # PBO measures selection bias among >= 2 candidates (Bailey et al. 2014).
        # For a single strategy stream, PBO is mathematically undefined.
        return PBOResult(
            pbo=float("nan"),
            is_oos_correlation=float("nan"),
            rank_logits=np.array([], dtype=np.float64),
            percentile_ranks=np.array([], dtype=np.float64),
            expected_is_sharpe=float("nan"),
            expected_oos_sharpe=float("nan"),
            sharpe_degradation=float("nan"),
            n_combinations=0,
            n_strategies=n_strategies,
        )

    if n_slices % 2 != 0:
        n_slices -= 1

    if t_samples < n_slices * 2:
        n_slices = max(4, (t_samples // 4) * 2)

    # Partition T into S contiguous chunks
    slice_bounds = np.linspace(0, t_samples, n_slices + 1, dtype=int)
    slices = [matrix[slice_bounds[i] : slice_bounds[i + 1], :] for i in range(n_slices)]

    half_s = n_slices // 2
    all_combs = list(combinations(range(n_slices), half_s))

    if len(all_combs) > max_combinations:
        # Randomly sample combinations if too many
        rng = np.random.default_rng(seed=42)
        sample_indices = rng.choice(len(all_combs), size=max_combinations, replace=False)
        combs_to_eval = [all_combs[i] for i in sample_indices]
    else:
        combs_to_eval = all_combs

    n_combs = len(combs_to_eval)
    percentile_ranks = np.zeros(n_combs)
    is_sharpes = np.zeros(n_combs)
    oos_sharpes = np.zeros(n_combs)

    for i, train_comb in enumerate(combs_to_eval):
        test_comb = [s for s in range(n_slices) if s not in train_comb]

        # Stack slices to create in-sample (IS) and out-of-sample (OOS) matrices
        train_mat = np.vstack([slices[s] for s in train_comb])
        test_mat = np.vstack([slices[s] for s in test_comb])

        # Compute IS and OOS Sharpes for all N strategies
        is_sr = _compute_sharpe_columns(train_mat)
        oos_sr = _compute_sharpe_columns(test_mat)

        # Replace NaNs
        is_sr = np.nan_to_num(is_sr, nan=-999.0)
        oos_sr = np.nan_to_num(oos_sr, nan=-999.0)

        # Find the strategy that performed best in-sample
        best_is_idx = int(np.argmax(is_sr))
        is_sharpes[i] = is_sr[best_is_idx]
        oos_sharpes[i] = oos_sr[best_is_idx]

        # Determine relative percentile rank of this strategy out-of-sample
        # rankdata returns 1..N
        oos_ranks = rankdata(oos_sr)
        relative_rank = oos_ranks[best_is_idx] / (n_strategies + 1.0)
        percentile_ranks[i] = relative_rank

    # PBO is the fraction of combinations where the best IS model has OOS rank <= 0.5 (below median)
    pbo = float(np.mean(percentile_ranks <= 0.5))

    # Logits: lambda_c = ln(w_c / (1 - w_c))
    # Clip to avoid log(0)
    clipped_ranks = np.clip(percentile_ranks, 1e-6, 1.0 - 1e-6)
    rank_logits = np.log(clipped_ranks / (1.0 - clipped_ranks))

    # Correlation between IS performance and OOS performance
    valid_mask = np.isfinite(is_sharpes) & np.isfinite(oos_sharpes)
    if np.sum(valid_mask) > 2:
        is_oos_corr = float(np.corrcoef(is_sharpes[valid_mask], oos_sharpes[valid_mask])[0, 1])
    else:
        is_oos_corr = 0.0

    mean_is_sr = float(np.mean(is_sharpes))
    mean_oos_sr = float(np.mean(oos_sharpes))
    degradation = float(mean_is_sr - mean_oos_sr)

    return PBOResult(
        pbo=pbo,
        is_oos_correlation=is_oos_corr,
        rank_logits=rank_logits,
        percentile_ranks=percentile_ranks,
        expected_is_sharpe=mean_is_sr,
        expected_oos_sharpe=mean_oos_sr,
        sharpe_degradation=degradation,
        n_combinations=n_combs,
        n_strategies=n_strategies,
    )
