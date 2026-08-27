"""Causal factor screening protocol and Double Machine Learning (DML).

Based on Marcos López de Prado & Vincent Zoonekynd (2025/2026), 'Correcting the Factor Mirage:
A Research Protocol for Causal Factor Investing', Journal of Portfolio Management, and
Chernozhukov et al. (2018), 'Double/debiased machine learning for treatment and structural parameters'.

Prevents 'factor mirages' caused by collider bias, confounding, and associational data mining.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor


class CausalFactorResult(NamedTuple):
    """Result of causal factor screening via Double Machine Learning (DML)."""

    factor_name: str
    causal_effect: float  # Treatment effect (theta)
    standard_error: float
    t_stat: float
    p_value: float
    is_causally_valid: bool  # True if significant after confounding control
    r2_factor_confounders: float  # How much factor is explained by confounders
    r2_return_confounders: float  # How much returns are explained by confounders


def double_ml_factor_effect(
    factor: pd.Series | np.ndarray,
    forward_returns: pd.Series | np.ndarray,
    confounders: pd.DataFrame | np.ndarray,
    n_folds: int = 5,
    alpha: float = 0.05,
    factor_name: str = "Factor",
) -> CausalFactorResult:
    """Estimate the true causal effect of a factor on forward returns using Double/Debiased ML (DML).

    Uses cross-fitting to avoid overfitting bias:
    1. Split data into K folds.
    2. For each fold k:
       - Train model g(Z) to predict returns Y from confounders Z on out-of-fold data.
       - Train model m(Z) to predict factor X from confounders Z on out-of-fold data.
       - Compute orthogonalized residuals:
         tilde_Y = Y - g_hat(Z)
         tilde_X = X - m_hat(Z)
    3. Estimate structural causal parameter:
       theta = (tilde_X' * tilde_Y) / (tilde_X' * tilde_X)

    Args:
        factor: Proposed alpha factor values (X).
        forward_returns: Future asset returns (Y).
        confounders: Matrix of market confounders (Z), e.g. market beta, size, sector, vol.
        n_folds: Number of cross-fitting folds.
        alpha: Significance level for causal validity (default 0.05).
        factor_name: Name of the factor.

    Returns:
        CausalFactorResult with estimated causal effect, standard error, and significance.
    """
    x = np.asarray(factor, dtype=float).flatten()
    y = np.asarray(forward_returns, dtype=float).flatten()
    z = np.asarray(confounders, dtype=float)

    if z.ndim == 1:
        z = z.reshape(-1, 1)

    # Clean NaNs
    valid_mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(z), axis=1)
    x = x[valid_mask]
    y = y[valid_mask]
    z = z[valid_mask]

    n_samples = len(x)
    if n_samples < 30:
        return CausalFactorResult(
            factor_name=factor_name,
            causal_effect=0.0,
            standard_error=1.0,
            t_stat=0.0,
            p_value=1.0,
            is_causally_valid=False,
            r2_factor_confounders=0.0,
            r2_return_confounders=0.0,
        )

    # Cross-fitting
    indices = np.arange(n_samples)
    np.random.seed(42)
    np.random.shuffle(indices)
    folds = np.array_split(indices, n_folds)

    x_res = np.zeros(n_samples)
    y_res = np.zeros(n_samples)

    for val_idx in folds:
        train_idx = np.setdiff1d(indices, val_idx)

        # Regress X on Z (Factor on Confounders)
        model_x = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
        model_x.fit(z[train_idx], x[train_idx])
        x_res[val_idx] = x[val_idx] - model_x.predict(z[val_idx])

        # Regress Y on Z (Returns on Confounders)
        model_y = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
        model_y.fit(z[train_idx], y[train_idx])
        y_res[val_idx] = y[val_idx] - model_y.predict(z[val_idx])

    # Orthogonalized DML estimate: theta = (x_res' * y_res) / (x_res' * x_res)
    denom = np.dot(x_res, x_res)
    if denom == 0:
        return CausalFactorResult(
            factor_name=factor_name,
            causal_effect=0.0,
            standard_error=1.0,
            t_stat=0.0,
            p_value=1.0,
            is_causally_valid=False,
            r2_factor_confounders=0.0,
            r2_return_confounders=0.0,
        )

    theta = float(np.dot(x_res, y_res) / denom)

    # Standard error under Neyman orthogonality
    u = y_res - theta * x_res
    var_theta = np.mean(u**2 * x_res**2) / ((denom / n_samples) ** 2) / n_samples
    se_theta = float(np.sqrt(max(var_theta, 1e-12)))

    t_stat = float(theta / se_theta) if se_theta > 0 else 0.0
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
    is_valid = bool(p_val < alpha and theta > 0)

    # R^2 with confounders
    r2_x = float(1.0 - np.var(x_res) / (np.var(x) + 1e-12))
    r2_y = float(1.0 - np.var(y_res) / (np.var(y) + 1e-12))

    return CausalFactorResult(
        factor_name=factor_name,
        causal_effect=theta,
        standard_error=se_theta,
        t_stat=t_stat,
        p_value=p_val,
        is_causally_valid=is_valid,
        r2_factor_confounders=max(0.0, r2_x),
        r2_return_confounders=max(0.0, r2_y),
    )


def benjamini_hochberg_fdr(
    p_values: list[float] | np.ndarray,
    q_target: float = 0.05,
) -> np.ndarray:
    """Apply Benjamini-Hochberg False Discovery Rate (FDR) control across multiple factors.

    Args:
        p_values: Array of p-values for tested factors.
        q_target: FDR significance threshold.

    Returns:
        Boolean mask of factors that pass FDR control (True = statistically valid).
    """
    p_vals = np.asarray(p_values)
    m = len(p_vals)
    if m == 0:
        return np.array([], dtype=bool)

    sorted_indices = np.argsort(p_vals)
    sorted_p = p_vals[sorted_indices]

    thresholds = (np.arange(1, m + 1) / m) * q_target
    passed = sorted_p <= thresholds

    if not np.any(passed):
        return np.zeros(m, dtype=bool)

    max_passed_idx = int(np.max(np.where(passed)[0]))
    cutoff_p = sorted_p[max_passed_idx]
    return np.asarray(p_vals <= cutoff_p, dtype=bool)
