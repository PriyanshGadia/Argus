"""Argus Data — Feature engineering sub-package."""

from argus_data.features.fractional_diff import (
    OptimalFracDiffResult,
    find_optimal_d,
    fractional_diff_ffd,
    get_weights,
    get_weights_ffd,
)
from argus_data.features.labeling import (
    apply_meta_labeling,
    get_daily_volatility,
    get_triple_barrier_labels,
)
from argus_data.features.rough_vol import (
    HurstEstimate,
    compute_rough_volatility_features,
    estimate_hurst_ghe,
    estimate_hurst_rs,
)
from argus_data.features.signatures import (
    SignatureMetadata,
    compute_path_signature,
    extract_rolling_signatures,
    lead_lag_transform,
    time_augment_path,
)
from argus_data.features.store import FeatureStoreRecord, PointInTimeFeaturePipeline

__all__ = [
    "FeatureStoreRecord",
    "HurstEstimate",
    "OptimalFracDiffResult",
    "PointInTimeFeaturePipeline",
    "SignatureMetadata",
    "apply_meta_labeling",
    "compute_path_signature",
    "compute_rough_volatility_features",
    "estimate_hurst_ghe",
    "estimate_hurst_rs",
    "extract_rolling_signatures",
    "find_optimal_d",
    "fractional_diff_ffd",
    "get_daily_volatility",
    "get_triple_barrier_labels",
    "get_weights",
    "get_weights_ffd",
    "lead_lag_transform",
    "time_augment_path",
]
