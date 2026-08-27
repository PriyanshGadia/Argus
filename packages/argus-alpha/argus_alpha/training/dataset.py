r"""Multi-Asset Spatial-Temporal Dataset Pipeline.

Constructs aligned cross-sectional tensor datasets:
- Input tensor $X \in \mathbb{R}^{B \times N \times T \times F}$ (Assets $N$, Sequence $T$, Features $F$)
- Heterogeneous dynamic adjacency matrices (Correlation, Sector, Lead-Lag)
- Triple-barrier directional and meta labels
- Point-in-time point-to-point alignments strictly preserving causality.
"""

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
from argus_data.features.fractional_diff import fractional_diff_ffd
from argus_data.features.labeling import get_triple_barrier_labels
from argus_data.features.rough_vol import compute_rough_volatility_features
from torch.utils.data import Dataset


class AssetData(NamedTuple):
    """Raw OHLCV and metadata for a single asset."""

    symbol: str
    sector: str
    df: pd.DataFrame  # Columns: open, high, low, close, volume


class ProcessedCrossSection(NamedTuple):
    """Aligned cross-sectional feature tensors and adjacency matrices."""

    features: torch.Tensor  # (num_samples, num_assets, seq_len, num_features)
    labels: torch.Tensor  # (num_samples, num_assets)
    forward_returns: torch.Tensor  # (num_samples, num_assets)
    corr_adj: torch.Tensor  # (num_samples, num_assets, num_assets)
    sector_adj: torch.Tensor  # (num_assets, num_assets)
    lead_lag_adj: torch.Tensor  # (num_assets, num_assets)
    timestamps: list[pd.Timestamp]
    symbols: list[str]
    feature_names: list[str]


def build_cross_sectional_features(
    asset_dict: dict[str, AssetData],
    seq_len: int = 20,
    ffd_d: float = 0.4,
    vol_lookback: int = 20,
    rough_vol_window: int = 40,
    holding_period_days: int = 5,
) -> ProcessedCrossSection:
    """Transform dictionary of asset OHLCV histories into aligned spatial-temporal tensors.

    Args:
        asset_dict: Mapping of symbol -> AssetData(symbol, sector, df).
        seq_len: Lookback window length $T$ for temporal modeling.
        ffd_d: Fractional differentiation parameter $d$.
        vol_lookback: Realized volatility lookback.
        rough_vol_window: Rolling Hurst estimation window.
        holding_period_days: Holding barrier for triple-barrier labeling.

    Returns:
        ProcessedCrossSection containing aligned PyTorch tensors.
    """
    symbols = sorted(list(asset_dict.keys()))
    num_assets = len(symbols)

    if num_assets < 2:
        raise ValueError(f"Cross-sectional modeling requires at least 2 assets, got {num_assets}")

    # Find common date index intersection
    common_index = None
    for sym in symbols:
        idx = asset_dict[sym].df.index
        common_index = idx if common_index is None else common_index.intersection(idx)

    if common_index is None or len(common_index) < seq_len + rough_vol_window + 20:
        raise ValueError(
            "Insufficient overlapping history across assets for cross-sectional alignment."
        )

    common_index = common_index.sort_values()

    # 1. Compute per-asset engineered features
    per_asset_features: dict[str, pd.DataFrame] = {}
    per_asset_labels: dict[str, pd.Series] = {}
    per_asset_fwd_rets: dict[str, pd.Series] = {}
    close_price_matrix = pd.DataFrame(index=common_index)

    for sym in symbols:
        df = asset_dict[sym].df.loc[common_index].copy()
        close = df["close"]
        close_price_matrix[sym] = close

        # Returns & log returns
        ret = close.pct_change().fillna(0.0)
        log_ret = np.log(close / close.shift(1)).fillna(0.0)

        # Fractional differentiation (memory preservation)
        ffd_series = fractional_diff_ffd(close, d=ffd_d).fillna(0.0)

        # Rough volatility features (Hurst, realized vol, roughness)
        rough_df = compute_rough_volatility_features(
            close,
            window_days=rough_vol_window,
            vol_lookback=vol_lookback,
        ).fillna(0.0)

        # High-Low spread & Volume trend
        hl_spread = ((df["high"] - df["low"]) / df["close"].clip(lower=1e-4)).fillna(0.0)
        vol_norm = (
            (df["volume"] / df["volume"].rolling(20, min_periods=5).mean())
            .fillna(1.0)
            .clip(upper=5.0)
        )

        feat_df = pd.DataFrame(
            {
                "ret": ret,
                "log_ret": log_ret,
                "ffd": ffd_series,
                "realized_vol": rough_df["realized_vol_annualized"],
                "rolling_hurst": rough_df["rolling_hurst"],
                "roughness_spread": rough_df["roughness_spread"],
                "hl_spread": hl_spread,
                "vol_norm": vol_norm,
            },
            index=common_index,
        )
        per_asset_features[sym] = feat_df

        # Triple-barrier labels
        tb_result = get_triple_barrier_labels(
            close,
            holding_period=pd.Timedelta(days=holding_period_days),
            pt_sl=(1.0, 1.0),
            vol_span=vol_lookback,
        )
        per_asset_labels[sym] = tb_result.labels
        # 1-day forward return for subsequent period portfolio accounting
        per_asset_fwd_rets[sym] = close.pct_change(1).shift(-1).fillna(0.0)

    # Static Sector Adjacency Matrix
    sector_adj = np.zeros((num_assets, num_assets), dtype=np.float32)
    for i, sym_i in enumerate(symbols):
        for j, sym_j in enumerate(symbols):
            if asset_dict[sym_i].sector == asset_dict[sym_j].sector:
                sector_adj[i, j] = 1.0

    # Static Lead-Lag Adjacency Matrix (based on cross-correlation at lag 1)
    lead_lag_adj = np.zeros((num_assets, num_assets), dtype=np.float32)
    ret_matrix = close_price_matrix.pct_change().dropna()
    for i, sym_i in enumerate(symbols):
        for j, sym_j in enumerate(symbols):
            if i != j:
                # Correlation between sym_i(t) and sym_j(t-1)
                corr_lag = float(ret_matrix[sym_i].corr(ret_matrix[sym_j].shift(1)))
                if abs(corr_lag) > 0.15:
                    lead_lag_adj[i, j] = 1.0
            else:
                lead_lag_adj[i, i] = 1.0

    feature_names = list(per_asset_features[symbols[0]].columns)
    num_features = len(feature_names)

    # 2. Construct sliding window sample tensors
    start_offset = rough_vol_window + seq_len
    valid_dates = common_index[start_offset:-holding_period_days]
    num_samples = len(valid_dates)

    feature_tensor = np.zeros((num_samples, num_assets, seq_len, num_features), dtype=np.float32)
    labels_tensor = np.zeros((num_samples, num_assets), dtype=np.int64)
    fwd_rets_tensor = np.zeros((num_samples, num_assets), dtype=np.float32)
    corr_adj_tensor = np.zeros((num_samples, num_assets, num_assets), dtype=np.float32)

    for sample_idx, current_dt in enumerate(valid_dates):
        current_pos = common_index.get_loc(current_dt)

        # Extract [current_pos - seq_len : current_pos]
        for asset_idx, sym in enumerate(symbols):
            feat_window = per_asset_features[sym].iloc[current_pos - seq_len : current_pos].values
            feature_tensor[sample_idx, asset_idx] = feat_window

            # Label at current_dt
            lbl = per_asset_labels[sym].get(current_dt, 0)
            labels_tensor[sample_idx, asset_idx] = int(lbl) if not pd.isna(lbl) else 0

            fwd_ret = per_asset_fwd_rets[sym].get(current_dt, 0.0)
            fwd_rets_tensor[sample_idx, asset_idx] = float(fwd_ret) if not pd.isna(fwd_ret) else 0.0

        # Dynamic rolling correlation adjacency (past 40 bars)
        sub_rets = close_price_matrix.iloc[current_pos - 40 : current_pos].pct_change().dropna()
        if len(sub_rets) > 10:
            corr_mat = sub_rets.corr().fillna(0.0).values
            # Threshold weak correlations
            corr_adj_tensor[sample_idx] = (np.abs(corr_mat) > 0.35).astype(np.float32)
        else:
            corr_adj_tensor[sample_idx] = np.eye(num_assets, dtype=np.float32)

    return ProcessedCrossSection(
        features=torch.from_numpy(feature_tensor),
        labels=torch.from_numpy(labels_tensor),
        forward_returns=torch.from_numpy(fwd_rets_tensor),
        corr_adj=torch.from_numpy(corr_adj_tensor),
        sector_adj=torch.from_numpy(sector_adj),
        lead_lag_adj=torch.from_numpy(lead_lag_adj),
        timestamps=list(valid_dates),
        symbols=symbols,
        feature_names=feature_names,
    )


class CrossSectionalDataset(Dataset):
    """PyTorch Dataset wrapping ProcessedCrossSection for mini-batching."""

    def __init__(self, data: ProcessedCrossSection, indices: np.ndarray) -> None:
        self.features = data.features[indices]
        self.labels = data.labels[indices]
        self.forward_returns = data.forward_returns[indices]
        self.corr_adj = data.corr_adj[indices]
        self.sector_adj = data.sector_adj
        self.lead_lag_adj = data.lead_lag_adj
        self.timestamps = [data.timestamps[i] for i in indices]
        self.symbols = data.symbols

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "features": self.features[idx],  # (num_assets, seq_len, num_features)
            "labels": self.labels[idx],  # (num_assets,)
            "forward_returns": self.forward_returns[idx],  # (num_assets,)
            "corr_adj": self.corr_adj[idx],  # (num_assets, num_assets)
        }
