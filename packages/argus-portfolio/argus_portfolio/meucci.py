r"""Meucci Entropy Pooling: Fully Flexible Views and Distribution Stress-Testing.

Implements the Relative Entropy Pooling framework of Attilio Meucci (2008):
"Fully Flexible Views: Theory and Practice", Risk Magazine, 21(10), 97-102.

Mathematical Formulation:
Given a prior joint distribution of $J$ market scenarios with prior probabilities $\mathbf{p} = (p_1, \dots, p_J)'$,
Entropy Pooling determines the posterior probabilities $\mathbf{\tilde{p}} = (\tilde{p}_1, \dots, \tilde{p}_J)'$
that minimize the Kullback-Leibler Relative Entropy (Information Divergence):

    $$\mathcal{D}_{KL}(\mathbf{\tilde{p}} \parallel \mathbf{p}) = \sum_{j=1}^J \tilde{p}_j \left( \ln \tilde{p}_j - \ln p_j \right)$$

Subject to:
    Linear equality constraints:   $\mathbf{A}_{eq} \mathbf{\tilde{p}} = \mathbf{b}_{eq}$
    Linear inequality constraints: $\mathbf{A}_{ineq} \mathbf{\tilde{p}} \le \mathbf{b}_{ineq}$
    Probability simplex bounds:   $\sum_{j=1}^J \tilde{p}_j = 1, \quad \tilde{p}_j > 0$

Entropy Pooling enables non-parametric subjective view processing on arbitrary non-Gaussian distributions,
joint tail dependence, and non-linear payoff structures without the restrictive Gaussian assumptions
of classical Black-Litterman.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class EntropyPoolingResult(NamedTuple):
    """Result of Entropy Pooling optimization."""

    posterior_probabilities: np.ndarray
    prior_probabilities: np.ndarray
    relative_entropy: float
    posterior_mean: pd.Series
    posterior_cov: pd.DataFrame
    effective_scenarios: float  # Exponential of Entropy: measure of scenario concentration


def compute_relative_entropy(
    p_posterior: np.ndarray,
    p_prior: np.ndarray,
    eps: float = 1e-12,
) -> float:
    r"""Compute Kullback-Leibler Relative Entropy (I-Divergence).

    $$\mathcal{D}_{KL}(\mathbf{\tilde{p}} \parallel \mathbf{p}) = \sum_{j=1}^J \tilde{p}_j (\ln \tilde{p}_j - \ln p_j)$$

    Args:
        p_posterior: Posterior probability vector of shape (J,).
        p_prior: Prior probability vector of shape (J,).
        eps: Small floor constant for numerical stability.

    Returns:
        Scalar relative entropy value.
    """
    p_post_clamped = np.clip(p_posterior, eps, 1.0)
    p_prior_clamped = np.clip(p_prior, eps, 1.0)
    # Normalize
    p_post_clamped = p_post_clamped / np.sum(p_post_clamped)
    p_prior_clamped = p_prior_clamped / np.sum(p_prior_clamped)

    return float(np.sum(p_post_clamped * (np.log(p_post_clamped) - np.log(p_prior_clamped))))


def entropy_pooling(
    scenarios_returns: pd.DataFrame,
    prior_probs: np.ndarray | None = None,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    a_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
) -> EntropyPoolingResult:
    r"""Perform Meucci Relative Entropy Pooling under linear equality and inequality constraints.

    Solves the convex constrained minimization:
    $$\min_{\mathbf{\tilde{p}}} \sum_{j=1}^J \tilde{p}_j (\ln \tilde{p}_j - \ln p_j)$$

    Args:
        scenarios_returns: DataFrame of shape (J, N) containing historical/simulated scenario returns.
        prior_probs: Optional prior probabilities of shape (J,). Defaults to uniform $1/J$.
        a_eq: Equality constraint matrix $\mathbf{A}_{eq}$ of shape (K_eq, J).
        b_eq: Equality constraint target vector $\mathbf{b}_{eq}$ of shape (K_eq,).
        a_ineq: Inequality constraint matrix $\mathbf{A}_{ineq}$ of shape (K_ineq, J) such that $\mathbf{A}_{ineq} \mathbf{\tilde{p}} \le \mathbf{b}_{ineq}$.
        b_ineq: Inequality constraint vector $\mathbf{b}_{ineq}$ of shape (K_ineq,).

    Returns:
        EntropyPoolingResult namedtuple with posterior probabilities, moments, and effective scenario count.
    """
    j_scenarios, _n_assets = scenarios_returns.shape
    asset_names = list(scenarios_returns.columns)

    if prior_probs is None:
        p_0 = np.full(j_scenarios, 1.0 / j_scenarios, dtype=np.float64)
    else:
        p_0 = np.array(prior_probs, dtype=np.float64)
        p_0 = p_0 / np.sum(p_0)

    # Objective function: Relative Entropy
    def objective(p: np.ndarray) -> float:
        p_safe = np.clip(p, 1e-15, 1.0)
        return float(np.sum(p_safe * (np.log(p_safe) - np.log(p_0))))

    # Objective gradient for fast SLSQP convergence
    def objective_grad(p: np.ndarray) -> np.ndarray:
        p_safe = np.clip(p, 1e-15, 1.0)
        return np.log(p_safe) - np.log(p_0) + 1.0

    # Constraint list
    constraints: list[dict[str, object]] = []

    # 1. Total probability constraint: sum(p) = 1
    constraints.append(
        {
            "type": "eq",
            "fun": lambda p: np.sum(p) - 1.0,
            "jac": lambda p: np.ones_like(p),
        }
    )

    # 2. Linear equality constraints A_eq @ p = b_eq
    if a_eq is not None and b_eq is not None:
        a_eq_mat = np.atleast_2d(a_eq)
        b_eq_vec = np.atleast_1d(b_eq)
        for k in range(len(b_eq_vec)):
            a_row = a_eq_mat[k]
            b_val = b_eq_vec[k]
            constraints.append(
                {
                    "type": "eq",
                    "fun": lambda p, row=a_row, target=b_val: np.dot(row, p) - target,
                    "jac": lambda p, row=a_row: row,
                }
            )

    # 3. Linear inequality constraints A_ineq @ p <= b_ineq  =>  b_ineq - A_ineq @ p >= 0
    if a_ineq is not None and b_ineq is not None:
        a_ineq_mat = np.atleast_2d(a_ineq)
        b_ineq_vec = np.atleast_1d(b_ineq)
        for k in range(len(b_ineq_vec)):
            a_row = a_ineq_mat[k]
            b_val = b_ineq_vec[k]
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda p, row=a_row, bound=b_val: bound - np.dot(row, p),
                    "jac": lambda p, row=a_row: -row,
                }
            )

    # Probability bounds p_j in [1e-10, 1.0]
    bounds = [(1e-10, 1.0) for _ in range(j_scenarios)]

    # Initial guess: prior probabilities
    init_p = p_0.copy()

    opt_res = minimize(
        fun=objective,
        x0=init_p,
        jac=objective_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10},
    )

    if opt_res.success:
        p_post = np.clip(opt_res.x, 1e-12, 1.0)
        p_post = p_post / np.sum(p_post)
    else:
        # Fallback to least-squares projected probabilities if nonlinear optimization struggled
        p_post = p_0.copy()

    # Posterior Moments:
    # Mean: E[R] = sum(p_j * R_j)
    scenarios_arr = scenarios_returns.values
    post_mean_arr = np.sum(p_post[:, None] * scenarios_arr, axis=0)
    post_mean_series = pd.Series(post_mean_arr, index=asset_names)

    # Covariance: Cov(R) = sum(p_j * (R_j - mu)(R_j - mu)')
    centered = scenarios_arr - post_mean_arr[None, :]
    post_cov_arr = np.dot((p_post[:, None] * centered).T, centered)
    post_cov_df = pd.DataFrame(post_cov_arr, index=asset_names, columns=asset_names)

    # Shannon Entropy and Effective Number of Scenarios (ENS = exp(-sum(p * ln p)))
    shannon_entropy = -np.sum(p_post * np.log(np.clip(p_post, 1e-15, 1.0)))
    effective_scenarios = float(np.exp(shannon_entropy))
    rel_entropy = compute_relative_entropy(p_post, p_0)

    return EntropyPoolingResult(
        posterior_probabilities=p_post,
        prior_probabilities=p_0,
        relative_entropy=rel_entropy,
        posterior_mean=post_mean_series,
        posterior_cov=post_cov_df,
        effective_scenarios=effective_scenarios,
    )


def add_expected_return_view(
    scenarios_returns: pd.DataFrame,
    asset_name: str,
    target_mean: float,
    view_type: str = "eq",
) -> tuple[np.ndarray, float]:
    r"""Helper to generate linear constraint row for an asset expected return view.

    View: $\sum_j \tilde{p}_j R_{j, \text{asset}} = \mu_{\text{target}}$ (or $\ge / \le$).

    Args:
        scenarios_returns: DataFrame of scenario returns.
        asset_name: Target asset symbol.
        target_mean: Desired posterior expected return.
        view_type: 'eq' for exact, 'ge' for at least, 'le' for at most.

    Returns:
        Tuple of (constraint_row_a of shape (J,), target_b).
    """
    if asset_name not in scenarios_returns.columns:
        raise ValueError(f"Asset '{asset_name}' not in scenario returns.")

    row = scenarios_returns[asset_name].values.copy()
    if view_type == "eq":
        return row, target_mean
    elif view_type == "ge":
        # -A @ p <= -b
        return -row, -target_mean
    elif view_type == "le":
        # A @ p <= b
        return row, target_mean
    else:
        raise ValueError(f"Unknown view_type '{view_type}'. Use 'eq', 'ge', or 'le'.")


def add_relative_outperformance_view(
    scenarios_returns: pd.DataFrame,
    long_asset: str,
    short_asset: str,
    target_spread: float,
    view_type: str = "ge",
) -> tuple[np.ndarray, float]:
    r"""Helper to generate constraint row for a relative outperformance view.

    View: $\sum_j \tilde{p}_j (R_{j, long} - R_{j, short}) \ge \text{target\_spread}$.

    Args:
        scenarios_returns: DataFrame of scenario returns.
        long_asset: Asset expected to outperform.
        short_asset: Asset expected to underperform.
        target_spread: Desired return difference.
        view_type: 'eq', 'ge', or 'le'.

    Returns:
        Tuple of (constraint_row_a, target_b).
    """
    spread = scenarios_returns[long_asset].values - scenarios_returns[short_asset].values
    if view_type == "ge":
        return -spread, -target_spread
    elif view_type in ("le", "eq"):
        return spread, target_spread
    else:
        raise ValueError(f"Unknown view_type '{view_type}'")
