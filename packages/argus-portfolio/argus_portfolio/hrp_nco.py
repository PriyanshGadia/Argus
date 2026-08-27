"""Hierarchical Risk Parity (HRP) and Nested Clustered Optimization (NCO).

Based on Marcos López de Prado (2016), 'Building Diversified Portfolios that Outperform Out-of-Sample',
Journal of Portfolio Management, and (2020) 'Machine Learning for Asset Managers', Chapter 7.

Solves the Markowitz curse (instability from inverting noisy covariance matrices) by:
1. Hierarchical clustering using Ward or Single linkage on correlation distance.
2. Quasi-diagonalization to group similar assets together.
3. Recursive bisection allocating inverse-variance weights down the tree.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


class PortfolioWeightsResult(NamedTuple):
    """Result of portfolio optimization."""

    weights: pd.Series
    ordered_symbols: list[str]
    dendrogram_linkage: np.ndarray


def correlation_distance(corr: np.ndarray) -> np.ndarray:
    """Compute distance matrix D_{i,j} = sqrt(0.5 * (1 - rho_{i,j})).

    Args:
        corr: (N, N) correlation matrix.

    Returns:
        (N, N) distance metric matrix where D_{i,j} in [0, 1].
    """
    return np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))


def quasi_diagonalize(linkage_matrix: np.ndarray) -> list[int]:
    """Quasi-diagonalize the covariance matrix by sorting tree clusters.

    Args:
        linkage_matrix: (N-1, 4) hierarchical clustering linkage matrix.

    Returns:
        Ordered list of original asset indices.
    """
    return list(leaves_list(linkage_matrix))


def get_cluster_variance(cov: np.ndarray, cluster_indices: list[int]) -> float:
    """Compute the total variance of a cluster under inverse-variance weighting.

    Args:
        cov: Full covariance matrix.
        cluster_indices: Sub-indices belonging to the cluster.

    Returns:
        Cluster variance scalar.
    """
    cov_slice = cov[np.ix_(cluster_indices, cluster_indices)]
    inv_diag = 1.0 / np.diag(cov_slice)
    weights = inv_diag / np.sum(inv_diag)
    cluster_var = float(weights @ cov_slice @ weights)
    return cluster_var


def hierarchical_risk_parity(
    returns_or_cov: pd.DataFrame | np.ndarray,
    is_cov: bool = False,
    linkage_method: str = "ward",
    symbols: list[str] | None = None,
) -> PortfolioWeightsResult:
    """Compute Hierarchical Risk Parity (HRP) portfolio weights.

    Args:
        returns_or_cov: Asset return history (T x N) or (N x N) covariance matrix.
        is_cov: True if returns_or_cov is already the covariance matrix.
        linkage_method: 'ward', 'single', 'complete', 'average'.
        symbols: Asset ticker symbols if passing a numpy array.

    Returns:
        PortfolioWeightsResult containing weights Series summing to 1.0 and dendrogram.
    """
    if is_cov:
        cov = np.asarray(returns_or_cov)
        std_diag = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std_diag, std_diag)
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        n_assets = cov.shape[0]
        syms = symbols or [f"Asset_{i}" for i in range(n_assets)]
    else:
        df = pd.DataFrame(returns_or_cov)
        cov = df.cov().values
        corr = df.corr().values
        n_assets = cov.shape[0]
        syms = (
            list(df.columns)
            if hasattr(df, "columns")
            else (symbols or [f"Asset_{i}" for i in range(n_assets)])
        )

    # Step 1: Distance matrix and hierarchical clustering
    dist_matrix = correlation_distance(corr)
    dist_condensed = squareform(dist_matrix, checks=False)

    if linkage_method == "ward":
        # Ward linkage requires Euclidean distances
        link = linkage(dist_condensed, method="ward")
    else:
        link = linkage(dist_condensed, method=linkage_method)

    # Step 2: Quasi-diagonalization
    ordered_indices = quasi_diagonalize(link)
    ordered_symbols = [syms[i] for i in ordered_indices]

    # Step 3: Recursive Bisection
    weights = pd.Series(1.0, index=ordered_indices)
    clusters: list[list[int]] = [ordered_indices]

    while len(clusters) > 0:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) > 1:
                split = len(cluster) // 2
                left_cluster = cluster[:split]
                right_cluster = cluster[split:]

                # Cluster variances
                var_left = get_cluster_variance(cov, left_cluster)
                var_right = get_cluster_variance(cov, right_cluster)

                # Allocation factor alpha
                total_var = var_left + var_right
                alpha = 1.0 - (var_left / total_var) if total_var > 0 else 0.5

                # Scale child cluster weights
                weights[left_cluster] *= alpha
                weights[right_cluster] *= 1.0 - alpha

                next_clusters.append(left_cluster)
                next_clusters.append(right_cluster)

        clusters = next_clusters

    # Map back to original symbol names
    weights.index = [syms[i] for i in weights.index]
    weights = weights.reindex(syms)

    # Normalize to exactly 1.0
    weights = weights / weights.sum()

    return PortfolioWeightsResult(
        weights=weights,
        ordered_symbols=ordered_symbols,
        dendrogram_linkage=link,
    )


def nested_clustered_optimization(
    returns_or_cov: pd.DataFrame | np.ndarray,
    n_clusters: int | None = None,
    symbols: list[str] | None = None,
) -> PortfolioWeightsResult:
    r"""Nested Clustered Optimization (NCO) algorithm (López de Prado 2020).

    Partitions covariance matrix $\boldsymbol{\Sigma}$ into $K$ clusters via hierarchical clustering.
    1. Computes optimal intra-cluster weights $\mathbf{w}_k$ per cluster $k$.
    2. Builds reduced cluster covariance $\tilde{\boldsymbol{\Sigma}} = \mathbf{W}' \boldsymbol{\Sigma} \mathbf{W}$.
    3. Computes inter-cluster weights $\tilde{\mathbf{w}}$ on $\tilde{\boldsymbol{\Sigma}}$.
    4. Computes final portfolio weights $\mathbf{w}^* = \mathbf{W} \tilde{\mathbf{w}}$.

    Args:
        returns_or_cov: DataFrame of returns or (N, N) covariance matrix.
        n_clusters: Number of clusters $K$. Defaults to $\max(2, \lfloor\sqrt{N}\rfloor)$.
        symbols: Optional list of asset symbols.

    Returns:
        PortfolioWeightsResult namedtuple.
    """
    if isinstance(returns_or_cov, pd.DataFrame):
        df = returns_or_cov
        if df.shape[0] == df.shape[1] and np.allclose(df.values, df.values.T):
            cov = df.values.astype(np.float64)
            d_inv = 1.0 / np.sqrt(np.diag(cov))
            corr = np.clip(cov * np.outer(d_inv, d_inv), -1.0, 1.0)
        else:
            cov = df.cov().values.astype(np.float64)
            corr = df.corr().values.astype(np.float64)
        syms = list(df.columns)
    else:
        cov = np.array(returns_or_cov, dtype=np.float64)
        d_inv = 1.0 / np.sqrt(np.diag(cov))
        corr = np.clip(cov * np.outer(d_inv, d_inv), -1.0, 1.0)
        n_assets = len(cov)
        syms = symbols or [f"Asset_{i}" for i in range(n_assets)]

    n_assets = len(syms)
    k_clusters = n_clusters or max(2, int(np.sqrt(n_assets)))
    k_clusters = min(k_clusters, n_assets)

    # 1. Cluster assets using Ward hierarchical linkage
    dist_matrix = correlation_distance(corr)
    dist_condensed = squareform(dist_matrix, checks=False)
    link = linkage(dist_condensed, method="ward")
    ordered_indices = quasi_diagonalize(link)
    ordered_symbols = [syms[i] for i in ordered_indices]

    # Split ordered assets into k clusters
    cluster_splits = np.array_split(ordered_indices, k_clusters)

    # 2. Intra-cluster optimization: Minimum-Variance per cluster
    w_intra = np.zeros((n_assets, k_clusters), dtype=np.float64)
    for k, cl_idx in enumerate(cluster_splits):
        if len(cl_idx) == 0:
            continue
        cov_k = cov[np.ix_(cl_idx, cl_idx)]
        # Min variance: w_k = (cov_k^-1 @ 1) / (1' @ cov_k^-1 @ 1)
        try:
            inv_cov_k = np.linalg.pinv(cov_k)
            w_k = np.sum(inv_cov_k, axis=1)
            w_k = np.maximum(w_k, 0.0)  # Long-only clamp
            l1_sum = np.sum(w_k)
            w_k = w_k / l1_sum if l1_sum > 0 else np.ones(len(cl_idx)) / len(cl_idx)
        except Exception:
            w_k = np.ones(len(cl_idx)) / len(cl_idx)

        w_intra[cl_idx, k] = w_k

    # 3. Inter-cluster optimization: Reduced cluster covariance
    cov_inter = w_intra.T @ cov @ w_intra
    try:
        inv_cov_inter = np.linalg.pinv(cov_inter)
        w_inter = np.sum(inv_cov_inter, axis=1)
        w_inter = np.maximum(w_inter, 0.0)
        l1_sum = np.sum(w_inter)
        w_inter = w_inter / l1_sum if l1_sum > 0 else np.ones(k_clusters) / k_clusters
    except Exception:
        w_inter = np.ones(k_clusters) / k_clusters

    # 4. Final combined weights: w* = W @ w_inter
    w_final = w_intra @ w_inter
    w_final = np.maximum(w_final, 0.0)
    w_final = w_final / np.sum(w_final)

    weights_series = pd.Series(w_final, index=syms)

    return PortfolioWeightsResult(
        weights=weights_series,
        ordered_symbols=ordered_symbols,
        dendrogram_linkage=link,
    )
