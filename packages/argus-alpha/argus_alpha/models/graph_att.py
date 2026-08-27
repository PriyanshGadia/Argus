"""Heterogeneous Dynamic Graph Attention Network (HD-GAT) with Causal Temporal Convolutions.

Based on modern financial spatial-temporal graph neural networks (THGNN / FSTGAT / GraphWaveNet).

Captures cross-sectional asset interactions across multiple heterogeneous relation types:
1. Dynamic Rolling Correlation edges (evolving daily based on return co-movement).
2. Static/Categorical Sector & Supply-Chain edges.
3. Asymmetric Lead-Lag spillover edges.
"""

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphEdgeTypes(NamedTuple):
    """Container for heterogeneous adjacency matrices."""

    correlation_adj: torch.Tensor  # (batch, num_nodes, num_nodes)
    sector_adj: torch.Tensor  # (num_nodes, num_nodes)
    lead_lag_adj: torch.Tensor  # (num_nodes, num_nodes)


class HeteroGATLayer(nn.Module):
    """Single Heterogeneous Graph Attention Layer with relation-specific attention heads."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_relations: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        alpha: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_relations = num_relations
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads

        # Relation-specific projections: (num_relations, num_heads, in_features, head_dim)
        self.W = nn.Parameter(torch.empty(num_relations, num_heads, in_features, self.head_dim))
        # Relation-specific attention vectors: (num_relations, num_heads, 2 * head_dim)
        self.a = nn.Parameter(torch.empty(num_relations, num_heads, 2 * self.head_dim))

        self.leaky_relu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)
        self.semantic_attention = nn.Linear(out_features, 1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a.unsqueeze(-1))

    def forward(self, h: torch.Tensor, adjs: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass over heterogeneous graphs.

        Args:
            h: Node representations (batch, num_nodes, in_features).
            adjs: List of adjacency matrices for each relation (each batch x N x N or N x N).

        Returns:
            Updated node representations (batch, num_nodes, out_features).
        """
        batch_size, num_nodes, _ = h.shape
        relation_outputs = []

        for r in range(self.num_relations):
            adj = adjs[r]
            if adj.ndim == 2:
                adj = adj.unsqueeze(0).expand(batch_size, -1, -1)

            # Project: (B, N, in_feat) x (num_heads, in_feat, head_dim) -> (B, num_heads, N, head_dim)
            h_proj = torch.einsum("bni,hio->bhno", h, self.W[r])

            # Self-attention score computation
            # a = [a_src || a_dst]
            a_src = self.a[r, :, : self.head_dim]  # (heads, head_dim)
            a_dst = self.a[r, :, self.head_dim :]  # (heads, head_dim)

            score_src = torch.einsum("bhno,ho->bhn", h_proj, a_src).unsqueeze(-1)  # (B, H, N, 1)
            score_dst = torch.einsum("bhno,ho->bhn", h_proj, a_dst).unsqueeze(-2)  # (B, H, 1, N)

            raw_scores = self.leaky_relu(score_src + score_dst)  # (B, H, N, N)

            # Mask with adjacency matrix
            mask = adj.unsqueeze(1) > 0  # (B, 1, N, N)
            scores = raw_scores.masked_fill(~mask, -1e9)

            attn_weights = F.softmax(scores, dim=-1)  # (B, H, N, N)
            attn_weights = self.dropout(attn_weights)

            # Aggregate neighbor features: (B, H, N, N) x (B, H, N, head_dim) -> (B, H, N, head_dim)
            h_prime = torch.einsum("bhij,bhjo->bhio", attn_weights, h_proj)
            # Concatenate heads: (B, N, num_heads * head_dim) = (B, N, out_features)
            h_prime = (
                h_prime.permute(0, 2, 1, 3)
                .contiguous()
                .view(batch_size, num_nodes, self.out_features)
            )
            relation_outputs.append(h_prime)

        # Semantic-level attention across relations
        stacked_relations = torch.stack(
            relation_outputs, dim=2
        )  # (B, N, num_relations, out_features)
        semantic_weights = F.softmax(
            self.semantic_attention(stacked_relations).squeeze(-1), dim=-1
        )  # (B, N, num_relations)
        fused = torch.einsum(
            "bnr,bnro->bno", semantic_weights, stacked_relations
        )  # (B, N, out_features)

        return fused
