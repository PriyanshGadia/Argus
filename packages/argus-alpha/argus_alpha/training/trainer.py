"""RSMG-Net Training and Out-of-Sample Evaluation Engine.

Executes CPCV fold training, multi-task optimization (Cross-Entropy + Return MSE + MoE Load Balancing),
and out-of-sample strategy return simulation.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from argus_alpha.models.rsmg_net import RSMGNet
from argus_alpha.training.dataset import CrossSectionalDataset, ProcessedCrossSection


class ModelTrainingResult(NamedTuple):
    """Training metrics and out-of-sample predictions."""

    model: RSMGNet
    train_losses: list[float]
    val_losses: list[float]
    oos_predictions: pd.DataFrame  # Columns: symbol, timestamp, prob_up, expected_move, forward_ret
    oos_strategy_returns: pd.Series


class RSMGNetTrainer:
    """End-to-end trainer and evaluator for RSMG-Net."""

    def __init__(
        self,
        d_model: int = 64,
        n_mamba_layers: int = 2,
        num_gat_heads: int = 2,
        num_regime_experts: int = 3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        max_epochs: int = 25,
        early_stopping_patience: int = 5,
        seed: int = 42,
    ) -> None:
        self.d_model = d_model
        self.n_mamba_layers = n_mamba_layers
        self.num_gat_heads = num_gat_heads
        self.num_regime_experts = num_regime_experts
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.seed = seed

    def _set_seed(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def train_and_evaluate(
        self,
        data: ProcessedCrossSection,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        device: torch.device | None = None,
    ) -> ModelTrainingResult:
        """Train RSMG-Net on train split and evaluate out-of-sample on validation split.

        Args:
            data: ProcessedCrossSection container.
            train_indices: Array of integer indices for training.
            val_indices: Array of integer indices for out-of-sample validation.
            device: torch.device (default CPU/CUDA auto-detected).

        Returns:
            ModelTrainingResult with trained model and out-of-sample equity performance.
        """
        self._set_seed()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_ds = CrossSectionalDataset(data, train_indices)
        val_ds = CrossSectionalDataset(data, val_indices)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        num_features = data.features.shape[-1]
        model = RSMGNet(
            in_features=num_features,
            sig_channels=min(4, num_features),
            sig_depth=2,
            d_model=self.d_model,
            n_mamba_layers=self.n_mamba_layers,
            num_relations=3,
            num_gat_heads=self.num_gat_heads,
            num_regime_experts=self.num_regime_experts,
        ).to(device)

        optimizer = optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bce_loss = nn.BCELoss()
        mse_loss = nn.MSELoss()

        sector_adj = data.sector_adj.to(device)
        lead_lag_adj = data.lead_lag_adj.to(device)

        best_val_loss = float("inf")
        patience_counter = 0
        train_losses: list[float] = []
        val_losses: list[float] = []
        best_state_dict = None

        for _epoch in range(self.max_epochs):
            model.train()
            total_train_loss = 0.0

            for batch in train_loader:
                feats = batch["features"].to(device)  # (B, N, T, F)
                labels = batch["labels"].to(device)  # (B, N)
                fwd_rets = batch["forward_returns"].to(device)  # (B, N)
                corr_adj = batch["corr_adj"].to(device)  # (B, N, N)

                adjs = [corr_adj, sector_adj, lead_lag_adj]

                optimizer.zero_grad()
                out = model(feats, adjs)
                reg_pred = out.regime_prediction

                # Target binary direction: 1 if positive return / label==1, 0 otherwise
                target_direction = (labels == 1).float()

                loss_dir = bce_loss(reg_pred.prob_up, target_direction)
                loss_ret = mse_loss(reg_pred.expected_move, fwd_rets)
                loss_balance = torch.relu(reg_pred.load_balancing_loss)

                # Composite loss
                loss = loss_dir + 10.0 * loss_ret + 0.1 * loss_balance
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_train_loss += float(loss.item())

            avg_train_loss = total_train_loss / max(1, len(train_loader))
            train_losses.append(avg_train_loss)

            # Validation pass
            model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    feats = batch["features"].to(device)
                    labels = batch["labels"].to(device)
                    fwd_rets = batch["forward_returns"].to(device)
                    corr_adj = batch["corr_adj"].to(device)

                    adjs = [corr_adj, sector_adj, lead_lag_adj]
                    out = model(feats, adjs)
                    reg_pred = out.regime_prediction

                    target_direction = (labels == 1).float()
                    loss_dir = bce_loss(reg_pred.prob_up, target_direction)
                    loss_ret = mse_loss(reg_pred.expected_move, fwd_rets)
                    val_loss = loss_dir + 10.0 * loss_ret
                    total_val_loss += float(val_loss.item())

            avg_val_loss = total_val_loss / max(1, len(val_loader))
            val_losses.append(avg_val_loss)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        # 3. Generate Out-of-Sample Predictions
        model.eval()
        oos_records = []
        with torch.no_grad():
            for sample_idx in val_indices:
                feats = data.features[sample_idx : sample_idx + 1].clone().to(device)
                corr_adj = data.corr_adj[sample_idx : sample_idx + 1].clone().to(device)
                adjs = [corr_adj, sector_adj, lead_lag_adj]

                out = model(feats, adjs)
                reg_pred = out.regime_prediction

                prob_up = reg_pred.prob_up.squeeze(0).cpu().numpy()
                expected_move = reg_pred.expected_move.squeeze(0).cpu().numpy()
                actual_ret = data.forward_returns[sample_idx].cpu().numpy()
                ts = data.timestamps[sample_idx]

                for asset_idx, sym in enumerate(data.symbols):
                    oos_records.append(
                        {
                            "timestamp": ts,
                            "symbol": sym,
                            "prob_up": float(prob_up[asset_idx]),
                            "expected_move": float(expected_move[asset_idx]),
                            "forward_ret": float(actual_ret[asset_idx]),
                        }
                    )

        oos_df = pd.DataFrame(oos_records)

        # Construct cross-sectional market-neutral portfolio strategy return
        # Demean scores across assets and normalize to unit gross leverage (\sum |w_i| = 1.0)
        def _calc_daily_pnl(group: pd.DataFrame) -> float:
            raw_scores = group["expected_move"].values + (group["prob_up"].values - 0.5)
            demeaned = raw_scores - np.mean(raw_scores)
            l1_norm = float(np.sum(np.abs(demeaned)))
            weights = demeaned / l1_norm if l1_norm > 1e-6 else np.zeros_like(demeaned)
            return float(np.sum(weights * group["forward_ret"].values))

        # Aggregate daily cross-sectional return
        daily_strategy_ret = (
            oos_df.groupby("timestamp")
            .apply(_calc_daily_pnl, include_groups=False)
            .rename("RSMG_NET_OOS")
        )

        return ModelTrainingResult(
            model=model,
            train_losses=train_losses,
            val_losses=val_losses,
            oos_predictions=oos_df,
            oos_strategy_returns=daily_strategy_ret,
        )
