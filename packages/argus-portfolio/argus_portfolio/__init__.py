"""Argus Portfolio — HRP/NCO, Meucci Entropy Pooling, Kelly sizing, execution simulators."""

from argus_portfolio.hrp_nco import (
    PortfolioWeightsResult,
    correlation_distance,
    hierarchical_risk_parity,
    nested_clustered_optimization,
)
from argus_portfolio.kelly import (
    KellyAllocation,
    compute_kelly_fraction,
    compute_meta_gated_kelly,
)
from argus_portfolio.meucci import (
    EntropyPoolingResult,
    add_expected_return_view,
    add_relative_outperformance_view,
    entropy_pooling,
)

__version__ = "0.1.0"

__all__ = [
    "EntropyPoolingResult",
    "KellyAllocation",
    "PortfolioWeightsResult",
    "add_expected_return_view",
    "add_relative_outperformance_view",
    "compute_kelly_fraction",
    "compute_meta_gated_kelly",
    "correlation_distance",
    "entropy_pooling",
    "hierarchical_risk_parity",
    "nested_clustered_optimization",
]
