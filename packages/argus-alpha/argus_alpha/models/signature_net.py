"""Signature Feature Encoder for RSMG-Net.

Processes continuous multi-channel financial streams (OHLCV, Fractional Diff, Rough Volatility)
into non-linear geometric path signature embeddings via Chen's identity and multi-scale pooling.
"""

import torch
import torch.nn as nn
from argus_data.features.signatures import TorchPathSignature, compute_signature_dimension


class MultiScaleSignatureEncoder(nn.Module):
    """Encodes multi-channel market paths across multiple temporal horizons into dense embeddings.

    Applies path signatures over short, medium, and long sub-windows to capture both high-frequency
    order flow/jump dynamics and macroscopic geometric trajectories.
    """

    def __init__(
        self,
        in_channels: int = 4,
        signature_depth: int = 2,
        d_model: int = 128,
        windows: tuple[int, ...] = (5, 10, 20),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.signature_depth = signature_depth
        self.windows = windows
        self.d_model = d_model

        self.sig_layer = TorchPathSignature(in_features=in_channels, depth=signature_depth)
        raw_sig_dim = compute_signature_dimension(in_channels, signature_depth)

        # Multi-scale projection: one projector per sub-window scale
        total_scale_dim = raw_sig_dim * len(windows)
        self.projection = nn.Sequential(
            nn.Linear(total_scale_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, path: torch.Tensor) -> torch.Tensor:
        """Encode path tensor into signature embedding vector.

        Args:
            path: Tensor of shape (batch, seq_len, in_channels).

        Returns:
            Embedding tensor of shape (batch, d_model).
        """
        batch_size, seq_len, _ = path.shape
        scale_signatures = []

        for window in self.windows:
            if seq_len >= window:
                sub_path = path[:, -window:, :]
            else:
                # Pad with initial value if sequence length is shorter than window
                pad_len = window - seq_len
                pad = path[:, 0:1, :].expand(batch_size, pad_len, -1)
                sub_path = torch.cat([pad, path], dim=1)

            sig = self.sig_layer(sub_path)
            scale_signatures.append(sig)

        fused_sigs = torch.cat(scale_signatures, dim=-1)  # (B, total_scale_dim)
        embedding = self.projection(fused_sigs)  # (B, d_model)
        return embedding
