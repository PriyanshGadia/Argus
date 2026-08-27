"""Point-in-Time Feature Store Integration.

Enforces AGENTS.md Section 5 Point-in-time correctness:
Features are stored and queried with strict as-of-date availability,
guaranteeing zero future information leakage into historical backtests.
"""

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from argus_data.features.fractional_diff import fractional_diff_ffd
from argus_data.features.rough_vol import compute_rough_volatility_features
from argus_data.features.signatures import extract_rolling_signatures


class FeatureStoreRecord:
    """A point-in-time feature vector for a symbol at a timestamp."""

    def __init__(
        self,
        time: datetime,
        symbol: str,
        feature_set: str,
        feature_vector: list[float],
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.time = time if time.tzinfo is not None else time.replace(tzinfo=UTC)
        self.symbol = symbol
        self.feature_set = feature_set
        self.feature_vector = feature_vector
        self.meta = meta or {}

    def to_dict(self) -> dict[str, Any]:
        """Convert record to dictionary matching ComputedFeature ORM model."""
        return {
            "time": self.time,
            "symbol": self.symbol,
            "feature_set": self.feature_set,
            "feature_vector": self.feature_vector,
            "metadata": self.meta,
        }


class PointInTimeFeaturePipeline:
    """Computes, caches, and queries point-in-time feature matrices."""

    def __init__(self, feature_set_name: str = "rsmg_v1") -> None:
        self.feature_set_name = feature_set_name
        self._records_cache: list[FeatureStoreRecord] = []

    def compute_symbol_features(
        self,
        symbol: str,
        df_ohlcv: pd.DataFrame,
        hurst_window: int = 40,
        sig_window: int = 20,
        sig_depth: int = 2,
        ffd_threshold: float = 1e-3,
    ) -> list[FeatureStoreRecord]:
        """Compute full point-in-time feature suite for a single asset.

        Args:
            symbol: Asset ticker.
            df_ohlcv: DataFrame with 'open', 'high', 'low', 'close', 'volume', indexed by datetime.
            hurst_window: Rolling window for rough volatility Hurst calculation.
            sig_window: Rolling window for path signatures.
            sig_depth: Truncation level for path signatures.

        Returns:
            List of FeatureStoreRecord objects.
        """
        if len(df_ohlcv) < max(hurst_window, sig_window) + 10:
            return []

        df = df_ohlcv.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("df_ohlcv must have a DatetimeIndex")

        # 1. Fractional Differencing
        ffd_series = fractional_diff_ffd(df["close"], d=0.4, thres=ffd_threshold)

        # 2. Rough Volatility / Hurst
        rvol_df = compute_rough_volatility_features(df["close"], window_days=hurst_window)

        # 3. Path Signatures
        sig_df = extract_rolling_signatures(
            df[["open", "high", "low", "close", "volume"]],
            window_length=sig_window,
            depth=sig_depth,
        )

        # Combine aligned features
        aligned = pd.concat(
            [
                ffd_series.rename("ffd_close"),
                rvol_df,
                sig_df,
            ],
            axis=1,
        ).dropna()

        records = []
        for ts, row in aligned.iterrows():
            ts_dt: datetime = ts.to_pydatetime() if isinstance(ts, pd.Timestamp) else ts  # type: ignore[assignment]
            vec = [float(v) for v in row.values]
            rec = FeatureStoreRecord(
                time=ts_dt,
                symbol=symbol,
                feature_set=self.feature_set_name,
                feature_vector=vec,
                meta={
                    "feature_names": list(aligned.columns),
                    "n_features": len(vec),
                },
            )
            records.append(rec)

        self._records_cache.extend(records)
        return records

    def query_as_of(
        self,
        symbol: str,
        as_of_date: datetime,
        lookback_bars: int = 60,
    ) -> pd.DataFrame:
        """Query feature history available strictly at or before as_of_date (no lookahead).

        Args:
            symbol: Target asset ticker.
            as_of_date: Point-in-time timestamp cut-off.
            lookback_bars: Maximum historical bars to retrieve.

        Returns:
            DataFrame of features indexed by timestamp.
        """
        as_of_dt = as_of_date if as_of_date.tzinfo is not None else as_of_date.replace(tzinfo=UTC)

        matching_recs = [
            r
            for r in self._records_cache
            if r.symbol == symbol and r.time <= as_of_dt and r.feature_set == self.feature_set_name
        ]

        if not matching_recs:
            return pd.DataFrame()

        # Sort by timestamp ascending
        matching_recs.sort(key=lambda x: x.time)
        selected = matching_recs[-lookback_bars:]

        feature_names = selected[0].meta.get("feature_names", [])
        times = [r.time for r in selected]
        data = np.array([r.feature_vector for r in selected])

        if len(feature_names) == data.shape[1]:
            columns = feature_names
        else:
            columns = [f"feat_{i}" for i in range(data.shape[1])]

        return pd.DataFrame(data, index=pd.DatetimeIndex(times), columns=columns)
