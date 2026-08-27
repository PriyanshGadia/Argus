"""RSMG-Net: Rough Volatility, Signatures, Mamba-3, and Dynamic Graph Attention Network.

Novel unified spatial-temporal alpha signal generator for cross-sectional multi-asset universes.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn

from argus_alpha.models.graph_att import HeteroGATLayer
from argus_alpha.models.mamba3 import HybridTemporalBackbone, Mamba3Config
from argus_alpha.models.regime_gate import MoERegimeGating, RegimePrediction
from argus_alpha.models.signature_net import MultiScaleSignatureEncoder


@dataclass
class RSMGNetConfig:
    """Architectural configuration for RSMG-Net."""

    in_features: int = 8
    sig_channels: int = 4
    sig_depth: int = 2
    sig_windows: tuple[int, ...] = (5, 10, 20)
    d_model: int = 64
    n_mamba_layers: int = 2
    num_relations: int = 3
    num_gat_heads: int = 2
    num_regime_experts: int = 3
    dropout: float = 0.1

    @classmethod
    def compact(cls, in_features: int = 8) -> "RSMGNetConfig":
        """Right-sized configuration for medium cross-sections (e.g. N=50) to prevent overfitting."""
        return cls(
            in_features=in_features,
            sig_channels=min(4, in_features),
            sig_depth=2,
            sig_windows=(5, 10),
            d_model=32,
            n_mamba_layers=1,
            num_relations=3,
            num_gat_heads=2,
            num_regime_experts=2,
            dropout=0.2,
        )

    @classmethod
    def standard(cls, in_features: int = 8) -> "RSMGNetConfig":
        """Standard configuration for deep temporal-graph modeling."""
        return cls(
            in_features=in_features,
            sig_channels=min(4, in_features),
            sig_depth=2,
            sig_windows=(5, 10, 20),
            d_model=64,
            n_mamba_layers=2,
            num_relations=3,
            num_gat_heads=2,
            num_regime_experts=3,
            dropout=0.1,
        )

    @classmethod
    def deep(cls, in_features: int = 32) -> "RSMGNetConfig":
        """High-capacity configuration for large universes (N >= 200) with tick-level data."""
        return cls(
            in_features=in_features,
            sig_channels=min(4, in_features),
            sig_depth=3,
            sig_windows=(5, 10, 20),
            d_model=128,
            n_mamba_layers=4,
            num_relations=3,
            num_gat_heads=4,
            num_regime_experts=4,
            dropout=0.1,
        )


class RSMGNetOutput(NamedTuple):
    """Full forward pass output of RSMG-Net."""

    regime_prediction: RegimePrediction
    temporal_features: torch.Tensor  # (batch, num_nodes, d_model)
    spatial_features: torch.Tensor  # (batch, num_nodes, d_model)
    signature_features: torch.Tensor  # (batch, num_nodes, d_model)


class RSMGNet(nn.Module):
    """Unified RSMG-Net model architecture.

    Pipelines:
    1. Multi-Scale Path Signature Encoder: Computes truncated iterated integrals over rough volatility & prices.
    2. Hybrid Mamba-3 Temporal Backbone: Models long-range sequence dependencies in O(L).
    3. Spatial-Temporal Fusion Layer: Combines temporal SSM states with geometric rough path signatures.
    4. Heterogeneous Dynamic GAT: Propagates cross-sectional multi-relational asset interactions.
    5. MoE Regime Gating: Routes to specialized market regime expert heads.
    """

    def __init__(
        self,
        in_features: int = 32,
        sig_channels: int = 4,
        sig_depth: int = 2,
        sig_windows: tuple[int, ...] = (5, 10, 20),
        d_model: int = 128,
        n_mamba_layers: int = 4,
        num_relations: int = 3,
        num_gat_heads: int = 4,
        num_regime_experts: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.sig_channels = min(sig_channels, in_features)
        self.d_model = d_model

        # 1. Signature Encoder for rough path geometric dynamics
        self.signature_encoder = MultiScaleSignatureEncoder(
            in_channels=self.sig_channels,
            signature_depth=sig_depth,
            d_model=d_model,
            windows=sig_windows,
            dropout=dropout,
        )

        # 2. Sequential feature projection
        self.input_projection = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 3. Hybrid Mamba-3 Temporal Backbone
        mamba_config = Mamba3Config(
            d_model=d_model,
            n_layers=n_mamba_layers,
            dropout=dropout,
        )
        self.temporal_backbone = HybridTemporalBackbone(mamba_config)

        # 4. Temporal + Signature Fusion
        self.sig_fusion = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 5. Heterogeneous Dynamic GAT Spatial Layer
        self.gat_layer = HeteroGATLayer(
            in_features=d_model,
            out_features=d_model,
            num_relations=num_relations,
            num_heads=num_gat_heads,
            dropout=dropout,
        )

        # Residual gating between temporal-signature and spatial features
        self.fusion_norm = nn.LayerNorm(d_model)

        # 6. MoE Regime Gating Output Head
        self.regime_gate = MoERegimeGating(
            in_features=d_model,
            num_experts=num_regime_experts,
            hidden_dim=d_model // 2,
        )

    def forward(
        self,
        x: torch.Tensor,
        adjs: list[torch.Tensor],
    ) -> RSMGNetOutput:
        """Forward pass of RSMG-Net.

        Args:
            x: Input feature tensor of shape (batch, num_nodes, seq_len, in_features).
            adjs: List of heterogeneous adjacency matrices for each relation type.

        Returns:
            RSMGNetOutput containing regime predictions, expected moves, CIs, and embeddings.
        """
        batch_size, num_nodes, seq_len, in_feat = x.shape

        # Flatten batch and node dims to run temporal backbone & signatures: (B * N, seq_len, in_feat)
        x_flat = x.view(batch_size * num_nodes, seq_len, in_feat)

        # 1. Multi-scale Path Signature Extraction over primary price/vol streams
        x_sig_channels = x_flat[:, :, : self.sig_channels]
        h_sig_flat = self.signature_encoder(x_sig_channels)  # (B * N, d_model)
        h_signature = h_sig_flat.view(batch_size, num_nodes, self.d_model)

        # 2. Sequential feature projection
        h_proj = self.input_projection(x_flat)  # (B * N, seq_len, d_model)

        # 3. Temporal sequence encoding via Mamba-3
        h_seq = self.temporal_backbone(h_proj)  # (B * N, seq_len, d_model)

        # Take final sequence step representation: (B * N, d_model)
        h_temporal_step = h_seq[:, -1, :]  # (B * N, d_model)
        h_temporal = h_temporal_step.view(batch_size, num_nodes, self.d_model)

        # 4. Fuse temporal SSM states with geometric rough path signatures
        h_temp_sig_flat = self.sig_fusion(
            torch.cat([h_temporal_step, h_sig_flat], dim=-1)
        )  # (B * N, d_model)
        h_temp_sig = h_temp_sig_flat.view(batch_size, num_nodes, self.d_model)

        # 5. Spatial message passing via Heterogeneous Dynamic GAT
        h_spatial = self.gat_layer(h_temp_sig, adjs)  # (B, N, d_model)

        # Fuse temporal-signature and spatial representations with residual connection
        h_fused = self.fusion_norm(h_temp_sig + h_spatial)

        # 6. MoE Regime Gating & multi-task prediction
        prediction = self.regime_gate(h_fused)

        return RSMGNetOutput(
            regime_prediction=prediction,
            temporal_features=h_temporal,
            spatial_features=h_spatial,
            signature_features=h_signature,
        )
