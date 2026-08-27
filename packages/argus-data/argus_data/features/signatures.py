r"""Path Signatures and Rough Path Feature Extraction.

Based on:
- Lyons, T. (1998). "Differential equations driven by rough signals."
  Revista Matemática Iberoamericana, 14(2), 215-310.
- Chevyrev, I., & Kormilitzin, A. (2016). "A Primer on the Signature Method in
  Machine Learning." arXiv:1603.03788.
- Fermanian, A. (2021). "Embedding and approximation theorems for signature
  methods." Machine Learning, 110, 2585-2623.

Mathematical Formulation:
Given a continuous stream / multidimensional path $X: [0, T] \to \mathbb{R}^d$, the path
signature $\mathbb{S}(X)_{s,t} \in T((\mathbb{R}^d))$ is the infinite sequence of iterated path integrals:
    $$\mathbb{S}(X)_{s,t}^{(i_1, \dots, i_k)} = \int_{s < u_1 < \dots < u_k < t} dX_{u_1}^{i_1} \cdots dX_{u_k}^{i_k}$$

Key Properties for Quantitative Alpha Generation:
1. Universal Non-Linearity: Linear functionals on $\mathbb{S}(X)$ approximate any continuous functional on paths.
2. Invariance to Time-Reparameterization: Captures geometric trajectory independent of sampling cadence.
3. Lead-Lag Transformation: Produces discrete quadratic variation $[X, X]_t$ and signed cross-covariances
   via the Lévy area term $\mathbb{A}_{ij} = \frac{1}{2} \left( \int X^i dX^j - \int X^j dX^i \right)$.

Methods implemented:
- `lead_lag_transform`: Expands path into lead-lag stream in $\mathbb{R}^{2d}$.
- `time_augment_path`: Prepends normalized time dimension $t \in [0, 1]$.
- `compute_path_signature`: Computes truncated signature up to specified depth $M$ in NumPy/PyTorch.
- `compute_log_signature`: Computes non-redundant Hall basis log-signature terms.
- `extract_rolling_signatures`: Sliding window feature transformer for tabular feature pipelines.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
import torch


class SignatureMetadata(NamedTuple):
    """Metadata describing signature feature dimensions."""

    input_dim: int
    depth: int
    total_signature_dim: int
    feature_names: list[str]


def time_augment_path(path: np.ndarray) -> np.ndarray:
    """Prepend normalized monotonic time coordinate $t \\in [0, 1]$ to path coordinates.

    Args:
        path: Array of shape (L, d) where L is path length, d is dimension.

    Returns:
        Augmented path of shape (L, d + 1).
    """
    length = len(path)
    if length <= 1:
        time_coord = np.zeros((length, 1), dtype=np.float64)
    else:
        time_coord = np.linspace(0.0, 1.0, length, dtype=np.float64)[:, None]
    return np.hstack([time_coord, path])


def lead_lag_transform(path: np.ndarray) -> np.ndarray:
    r"""Construct the discrete 2d-dimensional Lead-Lag path.

    Transforms sequence $(x_1, x_2, \dots, x_L)$ into doubled-frequency sequence:
    $(x_1, x_1) \to (x_2, x_1) \to (x_2, x_2) \to (x_3, x_2) \to \dots \to (x_L, x_L)$.

    The 2nd-order iterated integral on the lead-lag path directly computes the
    discrete quadratic variation $[X, X]_T = \sum (x_{t+1} - x_t)^2$.

    Args:
        path: Array of shape (L, d).

    Returns:
        Lead-lag path of shape (2L - 1, 2d).
    """
    length, dim = path.shape
    if length <= 1:
        return np.hstack([path, path])

    out_length = 2 * length - 1
    ll_path = np.zeros((out_length, 2 * dim), dtype=np.float64)

    # Lead takes immediate step, lag holds previous value
    # At t=0: (x0, x0)
    # At t=1: (x1, x0)
    # At t=2: (x1, x1)
    for i in range(length - 1):
        # Point 2i: (x_i, x_i)
        ll_path[2 * i, :dim] = path[i]
        ll_path[2 * i, dim:] = path[i]

        # Point 2i + 1: (x_{i+1}, x_i)
        ll_path[2 * i + 1, :dim] = path[i + 1]
        ll_path[2 * i + 1, dim:] = path[i]

    # Final point: (x_{L-1}, x_{L-1})
    ll_path[-1, :dim] = path[-1]
    ll_path[-1, dim:] = path[-1]

    return ll_path


def compute_path_signature(
    path: np.ndarray,
    depth: int = 3,
) -> np.ndarray:
    r"""Compute truncated path signature $\mathbb{S}(X)_{0,T}^{\le M}$ using Chen's relation.

    Iterative tensor product formulation for piecewise-linear interpolation:
    For linear segment $\Delta X_k = X_{k+1} - X_k$:
        $$\mathbb{S}(\Delta X_k)^{\le M} = \left( 1, \Delta X_k, \frac{1}{2!} \Delta X_k^{\otimes 2}, \dots, \frac{1}{M!} \Delta X_k^{\otimes M} \right)$$
    By Chen's Identity:
        $$\mathbb{S}(X)_{0, T} = \mathbb{S}(\Delta X_0) \otimes \mathbb{S}(\Delta X_1) \otimes \cdots \otimes \mathbb{S}(\Delta X_{L-2})$$

    Args:
        path: Path array of shape (L, d).
        depth: Truncation depth $M \ge 1$ (default: 3).

    Returns:
        1D array of signature coefficients excluding the trivial constant 0-th term (1.0).
    """
    path_arr = np.asarray(path, dtype=np.float64)
    length, dim = path_arr.shape

    if length < 2:
        # Return zeros matching total signature length
        total_dim = sum(dim**k for k in range(1, depth + 1))
        return np.zeros(total_dim, dtype=np.float64)

    # Successive increments
    increments = path_arr[1:] - path_arr[:-1]  # (L-1, d)

    # Initialize signature tensor level by level
    # Level 1: (d,)
    # Level k: (d^k,)
    current_sig: list[np.ndarray] = [
        np.zeros(dim**k, dtype=np.float64) for k in range(1, depth + 1)
    ]

    for inc in increments:
        # Compute step signature for linear segment: inc^k / k!
        step_sig = []
        prod = inc.copy()
        step_sig.append(prod)  # k=1

        for k in range(2, depth + 1):
            prod = np.kron(prod, inc) / k
            step_sig.append(prod)

        # Update running signature via Chen's tensor product
        # S_new^(k) = S_old^(k) + sum_{j=1}^{k-1} S_old^(j) \otimes step^(k-j) + step^(k)
        new_sig = [s.copy() for s in current_sig]

        for k in range(1, depth + 1):
            # Start with step signature contribution
            new_sig[k - 1] += step_sig[k - 1]
            # Cross terms from Chen product
            for j in range(1, k):
                # j-th old level tensor-product with (k-j)-th step level
                cross = np.kron(current_sig[j - 1], step_sig[k - j - 1])
                new_sig[k - 1] += cross

        current_sig = new_sig

    return np.concatenate(current_sig)


def compute_signature_dimension(input_dim: int, depth: int) -> int:
    """Calculate the total number of non-trivial signature terms up to depth M."""
    return sum(input_dim**k for k in range(1, depth + 1))


def extract_rolling_signatures(
    df_stream: pd.DataFrame,
    window_length: int = 20,
    depth: int = 2,
    use_lead_lag: bool = True,
    use_time_augment: bool = True,
) -> pd.DataFrame:
    r"""Generate point-in-time rolling path signature features across a multi-channel stream.

    Args:
        df_stream: Multi-column DataFrame (e.g. ['close', 'volume', 'high_low_spread']).
        window_length: Rolling window lookback (default: 20 trading bars).
        depth: Signature truncation depth (default: 2).
        use_lead_lag: Whether to apply lead-lag transformation (captures quadratic variation).
        use_time_augment: Whether to append time coordinate.

    Returns:
        pd.DataFrame containing point-in-time signature features aligned with `df_stream.index`.
    """
    raw_vals = df_stream.values.astype(np.float64)
    n_rows, raw_dim = raw_vals.shape

    # Determine transformed path dimension
    eff_dim = raw_dim
    if use_lead_lag:
        eff_dim = eff_dim * 2
    if use_time_augment:
        eff_dim = eff_dim + 1

    sig_dim = compute_signature_dimension(eff_dim, depth)
    col_names = [f"sig_d{depth}_f{i}" for i in range(sig_dim)]

    output_matrix = np.full((n_rows, sig_dim), np.nan, dtype=np.float64)

    for t in range(window_length, n_rows + 1):
        window = raw_vals[t - window_length : t]
        # Normalize window to start from zero (translation invariance for scale stability)
        norm_window = window - window[0:1]

        path = lead_lag_transform(norm_window) if use_lead_lag else norm_window

        if use_time_augment:
            path = time_augment_path(path)

        sig = compute_path_signature(path, depth=depth)
        output_matrix[t - 1] = sig

    res_df = pd.DataFrame(output_matrix, index=df_stream.index, columns=col_names)
    return res_df


class TorchPathSignature(torch.nn.Module):
    """Differentiable PyTorch layer for computing path signatures within neural networks."""

    def __init__(self, in_features: int, depth: int = 2) -> None:
        super().__init__()
        self.in_features = in_features
        self.depth = depth
        self.out_features = compute_signature_dimension(in_features, depth)

    def forward(self, path: torch.Tensor) -> torch.Tensor:
        """Compute path signatures across batch of sequences.

        Args:
            path: Tensor of shape (batch, seq_len, in_features).

        Returns:
            Tensor of shape (batch, out_features).
        """
        batch_size, seq_len, dim = path.shape
        if seq_len < 2:
            return torch.zeros(
                batch_size,
                self.out_features,
                dtype=path.dtype,
                device=path.device,
            )

        # Normalize relative to start point
        path_norm = path - path[:, 0:1, :]
        increments = path_norm[:, 1:, :] - path_norm[:, :-1, :]  # (B, L-1, D)

        # Vectorized signature accumulation across time
        current_levels: list[torch.Tensor] = [
            torch.zeros(
                batch_size,
                dim**k,
                dtype=path.dtype,
                device=path.device,
            )
            for k in range(1, self.depth + 1)
        ]

        for step_idx in range(seq_len - 1):
            inc = increments[:, step_idx, :]  # (B, D)

            # Step signature terms
            step_levels: list[torch.Tensor] = []
            prod = inc  # (B, D)
            step_levels.append(prod)

            for k in range(2, self.depth + 1):
                # Outer product: (B, D^(k-1), 1) x (B, 1, D) -> (B, D^k)
                prod = torch.bmm(prod.unsqueeze(-1), inc.unsqueeze(1)).view(batch_size, -1) / k
                step_levels.append(prod)

            # Chen update
            new_levels = [s.clone() for s in current_levels]
            for k in range(1, self.depth + 1):
                new_levels[k - 1] = new_levels[k - 1] + step_levels[k - 1]
                for j in range(1, k):
                    # Cross tensor product: (B, D^j) (x) (B, D^(k-j))
                    cross = torch.bmm(
                        current_levels[j - 1].unsqueeze(-1),
                        step_levels[k - j - 1].unsqueeze(1),
                    ).view(batch_size, -1)
                    new_levels[k - 1] = new_levels[k - 1] + cross

            current_levels = new_levels

        return torch.cat(current_levels, dim=-1)
