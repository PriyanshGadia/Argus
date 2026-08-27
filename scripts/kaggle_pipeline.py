"""Argus Alpha: Kaggle GPU Training & Experiment Tracking Pipeline.

Designed to execute on free Kaggle P100/T4 GPU or local GPU/CPU environments.
Adheres strictly to AGENTS.md Section 7:
- Deterministic random seeding
- Comprehensive experiment logging (git hash, parameters, loss curves, data window)
- Checkpoint and out-of-sample prediction export
"""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from argus_alpha.models.rsmg_lite import RSMGLiteNestedCV
from argus_alpha.models.rsmg_net import RSMGNetConfig
from argus_alpha.training.backtest_harness import ComparativeBenchmarkSuite
from argus_alpha.training.dataset import AssetData, build_cross_sectional_features
from argus_alpha.training.trainer import RSMGNetTrainer
from argus_data.ingest.universe import get_universe
from argus_data.ingest.yfinance_feed import fetch_yfinance_ohlcv


def get_git_revision_hash() -> str:
    """Retrieve current git commit hash if in a git repository."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
    except Exception:
        return "UNKNOWN_OR_UNTRACKED"


def load_universe_bars(
    universe_name: str,
    start_date: str = "2018-01-01",
    end_date: str = "2026-08-01",
) -> dict[str, AssetData]:
    """Ingest historical price bars for all assets in the selected universe."""
    universe_assets = get_universe(universe_name)
    print(
        f"Ingesting market data for universe '{universe_name}' ({len(universe_assets)} assets)..."
    )

    asset_dict: dict[str, AssetData] = {}
    for asset in universe_assets:
        try:
            batch = fetch_yfinance_ohlcv(
                asset.symbol,
                exchange=asset.exchange,
                start_date=start_date,
                end_date=end_date,
            )
            df = batch.data
            if len(df) >= 200:
                asset_dict[asset.symbol] = AssetData(
                    symbol=asset.symbol, sector=asset.sector, df=df
                )
                print(f"  [OK] {asset.symbol} ({asset.sector}): {len(df)} daily bars.")
            else:
                print(f"  [WARN] {asset.symbol}: Insufficient bars ({len(df)}), skipped.")
        except Exception as exc:
            print(f"  [FAIL] {asset.symbol}: Failed to ingest ({exc}), skipped.")

    if len(asset_dict) < 4:
        raise RuntimeError(f"Insufficient assets successfully fetched ({len(asset_dict)} < 4).")

    return asset_dict


def run_gpu_training_pipeline(
    universe_name: str = "NIFTY_50",
    model_type: str = "all",  # "all", "rsmg_lite", "compact_net", "standard_net"
    start_date: str = "2018-01-01",
    end_date: str = "2026-08-01",
    split_date: str = "2023-01-01",
    max_epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    output_dir: str = "runs",
) -> dict[str, Any]:
    """Execute complete GPU training, evaluation, and experiment logging run."""
    run_timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_id = f"ARGUS_{universe_name}_{model_type.upper()}_{run_timestamp}"
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    git_hash = get_git_revision_hash()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 90)
    print(f"ARGUS ALPHA: INSTITUTIONAL CLOUD PIPELINE | Run ID: {run_id}")
    print(
        f"Universe: {universe_name} | Model: {model_type} | Device: {device} | Git Hash: {git_hash}"
    )
    print("=" * 90)

    # 1. Ingest Data
    asset_dict = load_universe_bars(universe_name, start_date, end_date)

    # 2. Build Cross-Sectional Features
    print(
        "\n[Step 2/5] Constructing Spatial-Temporal Graph Tensors (FFD + Rough Vol + Signatures)..."
    )
    cross_section = build_cross_sectional_features(
        asset_dict,
        seq_len=20,
        ffd_d=0.4,
        vol_lookback=20,
        rough_vol_window=40,
        holding_period_days=5,
    )

    timestamps = pd.DatetimeIndex(
        [
            ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
            for ts in cross_section.timestamps
        ]
    )
    n_samples = len(timestamps)
    print(
        f"  Processed {n_samples} cross-sectional samples across {len(cross_section.symbols)} assets."
    )
    print(f"  Feature tensor shape: {cross_section.features.shape}")

    # 3. In-Sample vs Out-of-Sample Split
    split_cutoff = pd.Timestamp(split_date, tz="UTC")
    train_mask = timestamps < split_cutoff
    test_mask = timestamps >= split_cutoff

    train_indices = np.where(train_mask)[0]
    test_indices = np.where(test_mask)[0]

    print("\n[Step 3/5] Temporal Partitioning:")
    print(
        f"  In-Sample (Train)   : {len(train_indices)} samples ({timestamps[train_indices[0]].date()} to {timestamps[train_indices[-1]].date()})"
    )
    print(
        f"  Out-of-Sample (Test): {len(test_indices)} samples ({timestamps[test_indices[0]].date()} to {timestamps[test_indices[-1]].date()})"
    )

    suite = ComparativeBenchmarkSuite(transaction_costs_bps=5.0)
    benchmark_results = []
    experiment_metrics: dict[str, Any] = {}

    close_df = pd.DataFrame({sym: asset_dict[sym].df["close"] for sym in cross_section.symbols})
    oos_dates = timestamps[test_indices]

    # Baseline 1: Buy & Hold
    bh_rets = close_df.pct_change().mean(axis=1).reindex(oos_dates).dropna()
    bh_bm = suite.evaluate_returns_series(
        strategy_name="Buy & Hold (Equal Weight Universe)",
        returns=bh_rets,
        n_trials=1,
        benchmark_sharpe=0.0,
    )
    benchmark_results.append(bh_bm)

    # Baseline 2: AQR TSMOM
    market_price = close_df.mean(axis=1).reindex(oos_dates).dropna()
    tsmom_bm, _ = suite.run_tsmom_comparison(
        prices=market_price,
        lookback_periods=126,
        vol_lookback=40,
        n_trials=10,
    )
    benchmark_results.append(tsmom_bm)

    # 4. Model Training: RSMG-Lite (Nested CV & Feature Importance)
    if model_type in ["all", "rsmg_lite"]:
        print("\n[Step 4a] Training RSMG-Lite with Nested Cross-Validation...")
        nested_search = RSMGLiteNestedCV(random_state=seed)
        lite_res, search_summary = nested_search.search_and_evaluate(
            data=cross_section,
            train_indices=train_indices,
            val_indices=test_indices,
        )

        lite_bm = suite.evaluate_returns_series(
            strategy_name=f"RSMG-Lite (GBDT on Signatures, N={search_summary['n_trials']})",
            returns=lite_res.oos_strategy_returns,
            n_trials=search_summary["n_trials"],
            benchmark_sharpe=0.0,
            candidate_returns_matrix=lite_res.candidate_returns_matrix,
        )
        benchmark_results.append(lite_bm)
        experiment_metrics["rsmg_lite"] = {
            "search_summary": search_summary,
            "performance": lite_bm.__dict__,
            "feature_importances": lite_res.feature_importances,
        }

        # Save feature importance
        imp_path = run_dir / "feature_importance.json"
        with open(imp_path, "w", encoding="utf-8") as f:
            json.dump(lite_res.feature_importances, f, indent=2)
        print(f"  [OK] Feature importances saved to {imp_path}")

        # Save candidate matrix
        cand_path = run_dir / "rsmg_lite_candidate_returns.csv"
        lite_res.candidate_returns_matrix.to_csv(cand_path)
        print(f"  [OK] Candidate returns saved to {cand_path}")

    # 5. Model Training: RSMG-Net (Deep / Compact on GPU)
    if model_type in ["all", "compact_net", "standard_net"]:
        print(f"\n[Step 4b] Training RSMG-Net ({model_type.upper()}) on {device.upper()}...")
        config = (
            RSMGNetConfig.compact(in_features=cross_section.features.shape[-1])
            if model_type == "compact_net" or model_type == "all"
            else RSMGNetConfig.standard(in_features=cross_section.features.shape[-1])
        )

        trainer = RSMGNetTrainer(
            d_model=config.d_model,
            n_mamba_layers=config.n_mamba_layers,
            num_gat_heads=config.num_gat_heads,
            num_regime_experts=config.num_regime_experts,
            batch_size=batch_size,
            lr=lr,
            max_epochs=max_epochs,
            early_stopping_patience=6,
            seed=seed,
        )

        start_time = time.time()
        net_res = trainer.train_and_evaluate(
            data=cross_section,
            train_indices=train_indices,
            val_indices=test_indices,
        )
        elapsed_seconds = time.time() - start_time
        print(f"  RSMG-Net training complete in {elapsed_seconds:.1f}s.")

        net_bm = suite.evaluate_returns_series(
            strategy_name=f"RSMG-Net ({'Compact' if config.d_model == 32 else 'Standard'})",
            returns=net_res.oos_strategy_returns,
            n_trials=50,
            benchmark_sharpe=0.0,
        )
        benchmark_results.append(net_bm)
        experiment_metrics["rsmg_net"] = {
            "config": config.__dict__,
            "elapsed_seconds": elapsed_seconds,
            "performance": net_bm.__dict__,
            "train_loss": net_res.train_losses,
            "val_loss": net_res.val_losses,
        }

        # Save checkpoint
        ckpt_path = run_dir / "rsmg_net_checkpoint.pt"
        torch.save(net_res.model.state_dict(), ckpt_path)
        print(f"  [OK] Model checkpoint saved to {ckpt_path}")

        # Save predictions
        pred_path = run_dir / "rsmg_net_oos_predictions.csv"
        net_res.oos_predictions_df.to_csv(pred_path, index=False)
        print(f"  [OK] Predictions saved to {pred_path}")

    # Display Final Benchmark Table
    print("\n" + "=" * 105)
    print(
        f"{'Strategy / Model':<50} | {'Ann. Ret':>9} | {'Ann. Vol':>9} | {'Sharpe':>7} | {'Max DD':>8} | {'DSR (N)':>8} | {'PBO':>6}"
    )
    print("-" * 105)
    for res in benchmark_results:
        pbo_str = f"{res.pbo:>6.2f}" if np.isfinite(res.pbo) else "   N/A"
        print(
            f"{res.strategy_name:<50} | "
            f"{res.annualized_return * 100.0:>8.2f}% | "
            f"{res.annualized_volatility * 100.0:>8.2f}% | "
            f"{res.sharpe_ratio:>7.2f} | "
            f"{res.max_drawdown * 100.0:>7.2f}% | "
            f"{res.deflated_sharpe_ratio:>8.3f} | "
            f"{pbo_str}"
        )
    print("=" * 105)

    # Save Experiment Card per AGENTS.md Section 7
    experiment_card = {
        "run_id": run_id,
        "timestamp": run_timestamp,
        "git_commit_hash": git_hash,
        "device": device,
        "universe": universe_name,
        "n_assets": len(cross_section.symbols),
        "symbols": cross_section.symbols,
        "training_window": {
            "start": str(timestamps[train_indices[0]].date()),
            "end": str(timestamps[train_indices[-1]].date()),
            "n_samples": len(train_indices),
        },
        "evaluation_window": {
            "start": str(timestamps[test_indices[0]].date()),
            "end": str(timestamps[test_indices[-1]].date()),
            "n_samples": len(test_indices),
        },
        "models_evaluated": experiment_metrics,
        "benchmark_table": [b.__dict__ for b in benchmark_results],
    }

    card_path = run_dir / "experiment_card.json"
    with open(card_path, "w", encoding="utf-8") as f:
        json.dump(experiment_card, f, indent=2, default=str)
    print(f"\n[OK] Experiment Card logged to {card_path}")

    return experiment_card


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Argus Cloud GPU Training & Tracking Pipeline")
    parser.add_argument(
        "--universe", type=str, default="NIFTY_50", help="NIFTY_50, NIFTY_10, CRYPTO, CROSS_ASSET"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "rsmg_lite", "compact_net", "standard_net"],
        help="Model architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir", type=str, default="runs", help="Output directory for experiment cards"
    )
    args = parser.parse_args()

    run_gpu_training_pipeline(
        universe_name=args.universe,
        model_type=args.model,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        output_dir=args.output_dir,
    )
