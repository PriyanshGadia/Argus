"""Mixture-of-Experts (MoE) Regime Gating Module.

Dynamically routes market states to regime-specialized expert heads:
1. Trending / Momentum Expert
2. Mean-Reverting / Statistical Arbitrage Expert
3. High-Volatility / Crisis Defense Expert
"""

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegimePrediction(NamedTuple):
    """Output of regime gating forward pass."""

    expected_move: torch.Tensor  # (batch, num_nodes)
    prob_up: torch.Tensor  # (batch, num_nodes)
    ci_lower: torch.Tensor  # (batch, num_nodes)
    ci_upper: torch.Tensor  # (batch, num_nodes)
    regime_probs: torch.Tensor  # (batch, num_nodes, num_experts)
    load_balancing_loss: torch.Tensor


class RegimeExpert(nn.Module):
    """Single regime expert head predicting directional probability and magnitude."""

    def __init__(self, in_features: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),  # [prob_logit, expected_move, log_vol, uncertainty]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, num_nodes, in_features).

        Returns:
            Tensor of shape (batch, num_nodes, 4).
        """
        return self.net(x)


class MoERegimeGating(nn.Module):
    """Mixture-of-Experts regime routing network with auxiliary load-balancing."""

    def __init__(
        self,
        in_features: int,
        num_experts: int = 3,
        hidden_dim: int = 64,
        noise_epsilon: float = 1e-2,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.noise_epsilon = noise_epsilon

        # Gating router network
        self.gate = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_experts),
        )

        # Specialized expert modules
        self.experts = nn.ModuleList(
            [RegimeExpert(in_features, hidden_dim) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> RegimePrediction:
        """Forward pass over batch of assets.

        Args:
            x: Node features from spatial-temporal backbone (batch, num_nodes, in_features).

        Returns:
            RegimePrediction NamedTuple with combined outputs and regime probabilities.
        """
        # Compute gating logits
        gate_logits = self.gate(x)  # (B, N, num_experts)

        # Add Gumbel noise during training for exploration
        if self.training and self.noise_epsilon > 0:
            noise = torch.randn_like(gate_logits) * self.noise_epsilon
            gate_logits = gate_logits + noise

        regime_probs = F.softmax(gate_logits, dim=-1)  # (B, N, num_experts)

        # Compute expert outputs
        expert_outputs = [expert(x) for expert in self.experts]  # list of (B, N, 4)
        stacked_experts = torch.stack(expert_outputs, dim=2)  # (B, N, num_experts, 4)

        # Weighted combination of expert outputs
        # regime_probs: (B, N, E, 1) * stacked: (B, N, E, 4) -> sum over E -> (B, N, 4)
        fused = torch.einsum("bne,bneo->bno", regime_probs, stacked_experts)  # (B, N, 4)

        prob_up = torch.sigmoid(fused[..., 0])
        expected_move = fused[..., 1]
        volatility = F.softplus(fused[..., 2]) + 1e-4

        # 95% Confidence interval (+- 1.96 * vol)
        ci_lower = expected_move - 1.96 * volatility
        ci_upper = expected_move + 1.96 * volatility

        # Auxiliary load balancing loss (Switch Transformer style)
        # Prevents one expert from dominating 100% of samples
        density_per_expert = regime_probs.mean(dim=(0, 1))  # (E,)
        load_balancing_loss = self.num_experts * torch.sum(density_per_expert**2) - 1.0

        return RegimePrediction(
            expected_move=expected_move,
            prob_up=prob_up,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            regime_probs=regime_probs,
            load_balancing_loss=load_balancing_loss,
        )
