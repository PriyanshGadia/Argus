"""Argus: Zero-Compute Local Institutional Evaluator.

Takes prediction CSVs and candidate return matrices generated on Colab or Kaggle GPU
and evaluates institutional metrics locally with zero heavy compute:
- Deflated Sharpe Ratio (DSR) with explicit trial multiplicity N
- Probabilistic Sharpe Ratio (PSR)
- Probability of Backtest Overfitting (PBO) via CSCV
- Production Capital Allocation Gate evaluation (PBO < 0.30, DSR >= 0.95)
- Publication-ready LaTeX & Markdown benchmark tables
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from argus_alpha.training.backtest_harness import ComparativeBenchmarkSuite, StrategyBenchmarkResult


def evaluate_predictions_artifact(
    run_dir_or_file: str,
    n_trials: int = 20,
    friction_bps: float = 5.0,
    risk_free_rate: float = 0.05,
) -> list[StrategyBenchmarkResult]:
    """Evaluate predictions and candidate returns from an exported cloud run."""
    path = Path(run_dir_or_file)
    suite = ComparativeBenchmarkSuite(
        transaction_costs_bps=friction_bps,
        risk_free_rate=risk_free_rate,
    )

    results: list[StrategyBenchmarkResult] = []

    # Case 1: Directory with experiment_card.json
    if path.is_dir():
        card_file = path / "experiment_card.json"
        cand_file = path / "rsmg_lite_candidate_returns.csv"
        pred_file = path / "rsmg_net_oos_predictions.csv"
        net_ret_file = path / "rsmg_net_oos_returns.csv"

        lite_trials = n_trials
        net_trials = n_trials

        if card_file.exists():
            with open(card_file, encoding="utf-8") as f:
                card = json.load(f)
            print(
                f"Loaded Experiment Card: {card.get('run_id')} (Assets: {card.get('n_assets', 'N/A')})"
            )
            # Extract trial counts from card if available
            if (
                "rsmg_lite" in card
                and isinstance(card["rsmg_lite"], dict)
                and "n_trials" in card["rsmg_lite"]
            ):
                lite_trials = int(card["rsmg_lite"]["n_trials"])
            elif "n_trials" in card:
                lite_trials = int(card["n_trials"])

            if (
                "rsmg_net" in card
                and isinstance(card["rsmg_net"], dict)
                and "n_trials" in card["rsmg_net"]
            ):
                net_trials = int(card["rsmg_net"]["n_trials"])
            elif "rsmg_net_trials" in card:
                net_trials = int(card["rsmg_net_trials"])

        # Load and evaluate candidate matrix if present
        if cand_file.exists():
            cand_df = pd.read_csv(cand_file, index_col=0, parse_dates=True)
            primary_series = (
                cand_df["composite"] if "composite" in cand_df.columns else cand_df.iloc[:, 0]
            )
            # If multi-column candidate matrix present and trial count not explicitly set in card, use column count
            if not card_file.exists() and len(cand_df.columns) > 1:
                lite_trials = len(cand_df.columns)

            lite_res = suite.evaluate_returns_series(
                strategy_name=f"RSMG-Lite (GBDT on Signatures, N={lite_trials})",
                returns=primary_series,
                n_trials=lite_trials,
                candidate_returns_matrix=cand_df,
            )
            results.append(lite_res)

        # Load and evaluate direct neural returns if present
        if net_ret_file.exists():
            net_series_df = pd.read_csv(net_ret_file, index_col=0, parse_dates=True)
            if len(net_series_df.columns) > 1:
                if not card_file.exists():
                    net_trials = len(net_series_df.columns)
                primary_net = (
                    net_series_df["composite"]
                    if "composite" in net_series_df.columns
                    else net_series_df.iloc[:, 0]
                )
                net_res = suite.evaluate_returns_series(
                    strategy_name=f"RSMG-Net (Compact GPU Neural Model, N={net_trials})",
                    returns=primary_net,
                    n_trials=net_trials,
                    candidate_returns_matrix=net_series_df,
                )
            else:
                net_series = net_series_df.iloc[:, 0]
                net_res = suite.evaluate_returns_series(
                    strategy_name=f"RSMG-Net (Compact GPU Neural Model, N={net_trials})",
                    returns=net_series,
                    n_trials=net_trials,
                )
            results.append(net_res)
        elif pred_file.exists():
            pred_df = pd.read_csv(pred_file)
            if (
                "timestamp" in pred_df.columns
                and "weight" in pred_df.columns
                and "forward_ret" in pred_df.columns
            ):
                pred_df["pnl"] = pred_df["weight"] * pred_df["forward_ret"]
                daily_pnl = pred_df.groupby("timestamp")["pnl"].sum()
                net_res = suite.evaluate_returns_series(
                    strategy_name=f"RSMG-Net (Deep Neural Composite, N={net_trials})",
                    returns=daily_pnl,
                    n_trials=net_trials,
                )
                results.append(net_res)

    # Case 2: Direct CSV file
    elif path.is_file():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if len(df.columns) > 1:
            # Multi-column candidate matrix
            primary_col = "composite" if "composite" in df.columns else df.columns[0]
            res = suite.evaluate_returns_series(
                strategy_name=path.stem,
                returns=df[primary_col],
                n_trials=n_trials,
                candidate_returns_matrix=df,
            )
        else:
            # Single returns series
            res = suite.evaluate_returns_series(
                strategy_name=path.stem,
                returns=df.iloc[:, 0],
                n_trials=n_trials,
            )
        results.append(res)

    return results


def print_institutional_report(results: list[StrategyBenchmarkResult]) -> None:
    """Print terminal, markdown, and LaTeX formatted reports with capital gate checks."""
    if not results:
        print("No results to display.")
        return

    print("\n" + "=" * 105)
    print(
        f"{'Strategy / Model':<48} | {'Ann. Ret':>9} | {'Ann. Vol':>9} | {'Sharpe':>7} | {'Max DD':>8} | {'DSR':>7} | {'PBO':>6} | Gate"
    )
    print("-" * 105)

    for r in results:
        pbo_str = f"{r.pbo:>6.2f}" if np.isfinite(r.pbo) else "   N/A"
        passed_gate = (
            (r.pbo < 0.30 if np.isfinite(r.pbo) else True)
            and r.deflated_sharpe_ratio >= 0.95
            and r.sharpe_ratio > 0.5
        )
        gate_str = "[PASS]" if passed_gate else "[FAIL]"

        print(
            f"{r.strategy_name:<48} | "
            f"{r.annualized_return * 100.0:>8.2f}% | "
            f"{r.annualized_volatility * 100.0:>8.2f}% | "
            f"{r.sharpe_ratio:>7.2f} | "
            f"{r.max_drawdown * 100.0:>7.2f}% | "
            f"{r.deflated_sharpe_ratio:>7.3f} | "
            f"{pbo_str} | {gate_str}"
        )
    print("=" * 105)

    # Gate Rationale
    print("\n[CAPITAL ALLOCATION GATE DIAGNOSIS (AGENTS.md Section 4 & 14)]:")
    for r in results:
        passed = (
            (r.pbo < 0.30 if np.isfinite(r.pbo) else True)
            and r.deflated_sharpe_ratio >= 0.95
            and r.sharpe_ratio > 0.5
        )
        if passed:
            print(f"  - {r.strategy_name}: APPROVED for Paper-Trading / Capital Allocation Gate.")
        else:
            pbo_diag = (
                f"PBO={r.pbo:.2f} >= 0.30" if np.isfinite(r.pbo) and r.pbo >= 0.30 else "PBO ok"
            )
            dsr_diag = (
                f"DSR={r.deflated_sharpe_ratio:.3f} < 0.95"
                if r.deflated_sharpe_ratio < 0.95
                else "DSR ok"
            )
            sr_diag = (
                f"Sharpe={r.sharpe_ratio:.2f} <= 0.50" if r.sharpe_ratio <= 0.50 else "Sharpe ok"
            )
            print(
                f"  - {r.strategy_name}: BLOCKED from production capital ({dsr_diag}, {pbo_diag}, {sr_diag})."
            )

    # LaTeX Table Snippet
    print("\n% LaTeX Table Row Snippet:")
    for r in results:
        pbo_tex = f"{r.pbo:.2f}" if np.isfinite(r.pbo) else "N/A"
        print(
            f"{r.strategy_name} & {r.annualized_return * 100.0:.2f}\\% & {r.annualized_volatility * 100.0:.2f}\\% & {r.sharpe_ratio:.2f} & {r.max_drawdown * 100.0:.2f}\\% & {r.deflated_sharpe_ratio:.3f} & {pbo_tex} \\\\"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Argus Zero-Compute Local Institutional Evaluator")
    parser.add_argument("path", type=str, help="Path to run directory or candidate CSV file")
    parser.add_argument(
        "--trials", type=int, default=20, help="Number of multiple-testing trials for DSR"
    )
    parser.add_argument("--friction", type=float, default=5.0, help="Transaction cost in bps")
    args = parser.parse_args()

    res = evaluate_predictions_artifact(args.path, n_trials=args.trials, friction_bps=args.friction)
    print_institutional_report(res)
