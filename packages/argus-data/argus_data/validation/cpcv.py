"""Combinatorial Purged Cross-Validation (CPCV) with Embargo.

Based on Marcos López de Prado (2018), 'Advances in Financial Machine Learning', Chapter 7.
Prevents information leakage between train and test sets caused by:
1. Overlapping label horizons (purging).
2. Autocorrelated market memory post-test (embargo).
"""

from collections.abc import Generator
from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd


class CVFold(NamedTuple):
    """A single CV split with purged and embargoed training and test indices."""

    train_indices: np.ndarray
    test_indices: np.ndarray
    fold_id: int


def purge_train_set(
    train_times: pd.Series,
    test_events: pd.DataFrame,
) -> pd.Series:
    """Purge training observations whose evaluation window overlaps with test events.

    An observation at time t_i with label horizon t_{i,1} is purged if
    [t_i, t_{i,1}] overlaps with any test event [t_j, t_{j,1}].

    Args:
        train_times: Series with index=event_time, values=label_end_time (t1).
        test_events: DataFrame with index=test_event_time, column 't1'=test_label_end_time.

    Returns:
        Filtered train_times Series with overlapping samples removed.
    """
    train = train_times.copy()
    for test_start, test_end in test_events["t1"].items():
        # Case 1: Train event starts during test window
        cond1 = (train.index >= test_start) & (train.index <= test_end)
        # Case 2: Train event ends during test window
        cond2 = (train >= test_start) & (train <= test_end)
        # Case 3: Train event wraps around test window
        cond3 = (train.index <= test_start) & (train >= test_end)

        overlapping = cond1 | cond2 | cond3
        train = train[~overlapping]

    return train


def apply_embargo(
    test_events: pd.DataFrame,
    all_timestamps: pd.DatetimeIndex,
    embargo_pct: float = 0.01,
) -> pd.Timestamp:
    """Calculate the embargo cutoff timestamp following a test partition.

    Args:
        test_events: DataFrame of test events with 't1' column.
        all_timestamps: Full sorted timeline of observations.
        embargo_pct: Percentage of timeline to embargo after test end (default 1%).

    Returns:
        Embargo end timestamp.
    """
    last_test_end = test_events["t1"].max()
    embargo_offset = int(len(all_timestamps) * embargo_pct)
    loc = all_timestamps.get_indexer([last_test_end], method="bfill")[0]
    embargo_idx = min(loc + embargo_offset, len(all_timestamps) - 1)
    return all_timestamps[embargo_idx]


class CombinatorialPurgedKFold:
    """Combinatorial Purged Cross-Validation (CPCV) Generator.

    Splits N groups into all combinations of k test groups, purging overlapping
    sample horizons and applying an embargo buffer to the training set.

    For N groups and k test groups, yields C(N, k) distinct backtest paths.
    """

    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        embargo_pct: float = 0.01,
    ) -> None:
        """Initialize CPCV generator.

        Args:
            n_splits: Total number of groups (N).
            n_test_splits: Number of groups per test fold (k). C(N, k) total combinations.
            embargo_pct: Embargo fraction (0.01 = 1% of samples).
        """
        if n_test_splits >= n_splits:
            raise ValueError(f"n_test_splits ({n_test_splits}) must be < n_splits ({n_splits})")
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.embargo_pct = embargo_pct

    @property
    def num_combinations(self) -> int:
        """Total number of generated CV folds C(N, k)."""
        import math

        return math.comb(self.n_splits, self.n_test_splits)

    def split(
        self,
        events: pd.DataFrame,
    ) -> Generator[CVFold, None, None]:
        """Generate purged and embargoed train/test index pairs.

        Args:
            events: DataFrame with index=event_time, column 't1'=label_end_time.

        Yields:
            CVFold objects containing train_indices and test_indices (integer locs).
        """
        n_samples = len(events)
        all_indices = np.arange(n_samples)
        timestamps = events.index

        # Divide indices into N contiguous groups
        group_bounds = np.linspace(0, n_samples, self.n_splits + 1, dtype=int)
        groups = [all_indices[group_bounds[i] : group_bounds[i + 1]] for i in range(self.n_splits)]

        # Iterate over all C(N, k) combinations of test groups
        for fold_id, test_group_comb in enumerate(
            combinations(range(self.n_splits), self.n_test_splits)
        ):
            # Combine test groups
            test_indices = np.concatenate([groups[g] for g in test_group_comb])
            test_events = events.iloc[test_indices]

            # Candidate train groups
            train_group_indices = [g for g in range(self.n_splits) if g not in test_group_comb]
            train_candidate_indices = np.concatenate([groups[g] for g in train_group_indices])
            train_candidates = events.iloc[train_candidate_indices]

            # 1. Purge: remove train samples overlapping with test windows
            purged_train = purge_train_set(train_candidates["t1"], test_events)

            # 2. Embargo: remove train samples immediately after test window
            if self.embargo_pct > 0:
                embargo_end = apply_embargo(test_events, timestamps, self.embargo_pct)
                # Filter train samples falling within test end -> embargo end
                test_start = test_events.index.min()
                embargoed = (purged_train.index > test_start) & (purged_train.index <= embargo_end)
                purged_train = purged_train[~embargoed]

            # Map back to integer indices
            final_train_indices = np.array(
                [events.index.get_loc(idx) for idx in purged_train.index]
            )

            yield CVFold(
                train_indices=final_train_indices,
                test_indices=test_indices,
                fold_id=fold_id,
            )
