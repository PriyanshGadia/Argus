"""Canonical Textbook Baselines & Unified Institutional Evaluation Script.

Evaluates:
1. Equal-Weight Buy & Hold (Market Beta)
2. 12-1M Price Momentum (Jegadeesh & Titman 1993)
3. 5-Day Short-Term Reversal (Lehmann 1990)
4. 60-Day Low-Volatility Anomaly (Baker et al. 2011)
5. RSMG-Lite (Tabular GBDT on Signatures + Rough Vol)
6. RSMG-Net (Deep Neural Composite Model)

Enforces AGENTS.md Section 4 Anti-Overfitting Gate:
- Deflated Sharpe Ratio (DSR) with explicit trial count N
- Probabilistic Sharpe Ratio (PSR)
- Combinatorial Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting (PBO)
- Out-of-sample period (2023-01-01 to 2026-08-01, 3.6 years)
- Explicit friction (5 bps per transaction)
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from argus_alpha.baselines.canonical import (
    backtest_cross_sectional_momentum,
    backtest_low_volatility_anomaly,
    backtest_short_term_reversal,
)
from argus_data.validation.dsr import (
    deflated_sharpe_ratio,
)
from argus_data.validation.pbo import probability_of_backtest_overfitting


def fetch_aligned_close_prices(
    symbols: list[str],
    start_date: str = "2018-01-01",
    end_date: str = "2026-08-01",
    cache_path: str = "data/clean_nifty_close_prices.csv",
) -> pd.DataFrame:
    """Download and cache aligned daily close prices for clean symbols.

    Args:
        symbols: List of clean asset tickers.
        start_date: Start date.
        end_date: End date.
        cache_path: Filepath for local caching.

    Returns:
        DataFrame of close prices indexed by DatetimeIndex.
    """
    cache_file = Path(cache_path)
    if cache_file.exists():
        print(f"Loading cached clean price matrix from: {cache_file}")
        df_cached = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        # Check if all symbols are present
        missing = [s for s in symbols if s not in df_cached.columns]
        if not missing:
            return df_cached

    print(
        f"Downloading historical data for {len(symbols)} clean tickers ({start_date} to {end_date})..."
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    data_dict: dict[str, pd.Series] = {}
    for idx, s in enumerate(symbols, start=1):
        try:
            t = yf.Ticker(s)
            h = t.history(
                start=start_date, end=end_date, interval="1d", auto_adjust=True, timeout=12
            )
            if h is not None and len(h) > 500:
                data_dict[s] = h["Close"].rename(s)
                print(f" [{idx:02d}/{len(symbols):02d}] {s:<15} ({len(h)} bars) OK")
            else:
                print(f" [{idx:02d}/{len(symbols):02d}] {s:<15} [SKIPPED - too few bars]")
        except Exception as e:
            print(f" [{idx:02d}/{len(symbols):02d}] {s:<15} [ERROR: {e}]")

    df_prices = pd.DataFrame(data_dict).dropna(how="all")
    # Forward-fill minor holiday mismatches then drop remaining NAs
    df_prices = df_prices.ffill().dropna()
    df_prices.to_csv(cache_file)
    print(
        f"Saved aligned price matrix ({df_prices.shape[0]} bars x {df_prices.shape[1]} assets) to {cache_file}"
    )
    return df_prices


def evaluate_strategy_full_metrics(
    daily_returns: pd.Series,
    candidate_matrix: pd.DataFrame | None = None,
    n_trials: int = 1,
    rf_annual: float = 0.05,
    name: str = "Strategy",
) -> dict[str, Any]:
    """Compute institutional metrics (Ann Ret, Vol, Sharpe, Max DD, PSR, DSR, PBO)."""
    clean_rets = daily_returns.dropna()
    if len(clean_rets) < 20:
        return {
            "name": name,
            "ann_ret": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "psr": 0.0,
            "dsr": 0.0,
            "n_trials": n_trials,
            "pbo": np.nan,
        }

    ann_ret = float(clean_rets.mean() * 252)
    ann_vol = float(clean_rets.std(ddof=1) * np.sqrt(252))
    sr = float((ann_ret - rf_annual) / ann_vol) if ann_vol > 1e-6 else 0.0

    # Max Drawdown
    cum = np.cumprod(1.0 + clean_rets.values)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0

    # PSR & DSR
    dsr_res = deflated_sharpe_ratio(
        clean_rets.values,
        n_trials=max(1, n_trials),
        annualization_factor=252.0,
    )
    psr = float(dsr_res.psr)
    dsr = float(dsr_res.dsr)

    # PBO via CSCV
    pbo_val = np.nan
    if candidate_matrix is not None and candidate_matrix.shape[1] >= 2:
        try:
            pbo_res = probability_of_backtest_overfitting(candidate_matrix, n_slices=10)
            pbo_val = float(pbo_res.pbo)
        except Exception as e:
            print(f"PBO computation exception for {name}: {e}")
            pbo_val = np.nan

    return {
        "name": name,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sr,
        "max_dd": max_dd,
        "psr": psr,
        "dsr": dsr,
        "n_trials": n_trials,
        "pbo": pbo_val,
    }


def run_full_unified_benchmark(
    report_json_path: str = "docs/data_integrity_report.json",
    colab_artifacts_dir: str = "notebook_artifacts/runs/colab_run",
    oos_start_date: str = "2023-01-01",
    oos_end_date: str = "2026-08-01",
) -> pd.DataFrame:
    """Run all canonical baselines and combine with RSMG models into one unified institutional table."""
    # 1. Load clean tickers from audit report
    audit_file = Path(report_json_path)
    if audit_file.exists():
        with open(audit_file, encoding="utf-8") as f:
            audit_data = json.load(f)
        clean_symbols = audit_data.get("clean_symbols", [])
        print(f"Loaded {len(clean_symbols)} verified clean symbols from {audit_file}")
    else:
        from argus_data.ingest.universe import NIFTY_50_SYMBOLS

        clean_symbols = NIFTY_50_SYMBOLS
        print(
            f"Audit report not found at {audit_file}, falling back to all {len(clean_symbols)} tickers."
        )

    # 2. Fetch clean price matrix
    df_prices = fetch_aligned_close_prices(
        clean_symbols, start_date="2018-01-01", end_date=oos_end_date
    )

    # 3. Slice to OOS window
    oos_mask = (df_prices.index >= oos_start_date) & (df_prices.index <= oos_end_date)
    df_oos_prices = df_prices.loc[oos_mask]

    print(
        f"\nEvaluating OOS Window: {oos_start_date} to {oos_end_date} ({len(df_oos_prices)} trading days)"
    )

    results: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Baseline 1: Equal-Weight Buy & Hold (Long-Only Market Beta)
    # -----------------------------------------------------------------------
    bh_daily = df_oos_prices.pct_change(1).dropna().mean(axis=1)
    bh_metrics = evaluate_strategy_full_metrics(
        bh_daily,
        n_trials=1,
        name="Buy & Hold (Equal-Weight Beta)",
    )
    results.append(bh_metrics)

    # -----------------------------------------------------------------------
    # Baseline 2: 12-1M Cross-Sectional Price Momentum (Jegadeesh & Titman 1993)
    # -----------------------------------------------------------------------
    # Candidate grid for CSCV PBO
    mom_lookbacks = [126, 189, 252, 315, 378]
    mom_candidates: dict[str, pd.Series] = {}
    for lb in mom_lookbacks:
        res = backtest_cross_sectional_momentum(
            df_prices, lookback_long=lb, skip_recent=21, quantile=0.20, friction_bps=5.0
        )
        mom_candidates[f"mom_lb_{lb}"] = res.daily_returns.loc[
            (res.daily_returns.index >= oos_start_date) & (res.daily_returns.index <= oos_end_date)
        ]
    df_mom_cand = pd.DataFrame(mom_candidates).dropna()
    best_mom_series = df_mom_cand["mom_lb_252"]

    mom_metrics = evaluate_strategy_full_metrics(
        best_mom_series,
        candidate_matrix=df_mom_cand,
        n_trials=len(mom_lookbacks),
        name="12-1M Momentum (Jegadeesh & Titman)",
    )
    results.append(mom_metrics)

    # -----------------------------------------------------------------------
    # Baseline 3: 5-Day Short-Term Reversal (Lehmann 1990)
    # -----------------------------------------------------------------------
    rev_lookbacks = [3, 5, 7, 10, 15]
    rev_candidates: dict[str, pd.Series] = {}
    for lb in rev_lookbacks:
        res = backtest_short_term_reversal(
            df_prices, lookback_days=lb, quantile=0.20, friction_bps=5.0
        )
        rev_candidates[f"rev_lb_{lb}"] = res.daily_returns.loc[
            (res.daily_returns.index >= oos_start_date) & (res.daily_returns.index <= oos_end_date)
        ]
    df_rev_cand = pd.DataFrame(rev_candidates).dropna()
    best_rev_series = df_rev_cand["rev_lb_5"]

    rev_metrics = evaluate_strategy_full_metrics(
        best_rev_series,
        candidate_matrix=df_rev_cand,
        n_trials=len(rev_lookbacks),
        name="5-Day Short-Term Reversal (Lehmann)",
    )
    results.append(rev_metrics)

    # -----------------------------------------------------------------------
    # Baseline 4: 60-Day Low-Volatility Anomaly (Baker et al. 2011)
    # -----------------------------------------------------------------------
    low_vol_windows = [30, 45, 60, 90, 120]
    low_vol_candidates: dict[str, pd.Series] = {}
    for win in low_vol_windows:
        res = backtest_low_volatility_anomaly(
            df_prices, vol_lookback=win, quantile=0.20, friction_bps=5.0
        )
        low_vol_candidates[f"lowvol_w_{win}"] = res.daily_returns.loc[
            (res.daily_returns.index >= oos_start_date) & (res.daily_returns.index <= oos_end_date)
        ]
    df_lowvol_cand = pd.DataFrame(low_vol_candidates).dropna()
    best_lowvol_series = df_lowvol_cand["lowvol_w_60"]

    lowvol_metrics = evaluate_strategy_full_metrics(
        best_lowvol_series,
        candidate_matrix=df_lowvol_cand,
        n_trials=len(low_vol_windows),
        name="60-Day Low-Volatility Anomaly (Baker)",
    )
    results.append(lowvol_metrics)

    # -----------------------------------------------------------------------
    # Model 5: RSMG-Lite (Tabular GBDT on Signatures + Rough Vol)
    # -----------------------------------------------------------------------
    colab_dir = Path(colab_artifacts_dir)
    rsmg_lite_file = colab_dir / "rsmg_lite_candidate_returns.csv"
    if rsmg_lite_file.exists():
        df_rsmg_lite_cand = pd.read_csv(rsmg_lite_file, index_col=0, parse_dates=True)
        # Select best candidate column or first column
        best_col = df_rsmg_lite_cand.columns[0]
        lite_series = df_rsmg_lite_cand[best_col]
        # Align OOS slice if needed
        lite_series = lite_series.loc[
            (lite_series.index >= oos_start_date) & (lite_series.index <= oos_end_date)
        ]
        df_rsmg_lite_cand_oos = df_rsmg_lite_cand.loc[lite_series.index]

        lite_metrics = evaluate_strategy_full_metrics(
            lite_series,
            candidate_matrix=df_rsmg_lite_cand_oos,
            n_trials=df_rsmg_lite_cand.shape[1],
            name="RSMG-Lite (Tabular GBDT on Signatures)",
        )
        results.append(lite_metrics)
    else:
        print(f"Warning: {rsmg_lite_file} not found.")

    # -----------------------------------------------------------------------
    # Model 6: RSMG-Net (Deep Neural Composite Model)
    # -----------------------------------------------------------------------
    rsmg_net_file = colab_dir / "rsmg_net_oos_returns.csv"
    if rsmg_net_file.exists():
        df_rsmg_net = pd.read_csv(rsmg_net_file, index_col=0, parse_dates=True)
        net_col = df_rsmg_net.columns[0]
        net_series = df_rsmg_net[net_col]
        net_series = net_series.loc[
            (net_series.index >= oos_start_date) & (net_series.index <= oos_end_date)
        ]

        # Read trial count from experiment_card.json if available
        exp_card_file = colab_dir / "experiment_card.json"
        n_trials_net = 50
        if exp_card_file.exists():
            with open(exp_card_file, encoding="utf-8") as f:
                card = json.load(f)
                n_trials_net = card.get("hyperparameters", {}).get(
                    "total_configurations_tested", 50
                )

        net_metrics = evaluate_strategy_full_metrics(
            net_series,
            candidate_matrix=df_rsmg_net if df_rsmg_net.shape[1] > 1 else None,
            n_trials=n_trials_net,
            name="RSMG-Net (Deep Neural Composite)",
        )
        results.append(net_metrics)
    else:
        print(f"Warning: {rsmg_net_file} not found.")

    # -----------------------------------------------------------------------
    # Format and Output Institutional Comparison Table
    # -----------------------------------------------------------------------
    table_rows = []
    for r in results:
        pbo_str = f"{r['pbo']:.2f}" if not np.isnan(r["pbo"]) else "N/A"
        # Determine status
        if r["pbo"] <= 0.30 and r["dsr"] >= 0.95:
            status = "PASSED CAPITAL GATE"
        elif r["ann_ret"] > 0.0:
            status = "Positive Edge"
        else:
            status = "Negative Edge"

        table_rows.append(
            {
                "Strategy / Model": r["name"],
                "Ann. Ret": f"{r['ann_ret'] * 100.0:.2f}%",
                "Ann. Vol": f"{r['ann_vol'] * 100.0:.2f}%",
                "Sharpe": f"{r['sharpe']:.2f}",
                "Max DD": f"{r['max_dd'] * 100.0:.2f}%",
                "DSR (N trials)": f"{r['dsr']:.3f} (N={r['n_trials']})",
                "PBO": pbo_str,
                "Status": status,
            }
        )

    df_table = pd.DataFrame(table_rows)

    print("\n" + "=" * 110)
    print("INSTITUTIONAL QUANTITATIVE BENCHMARK COMPARISON (OOS 2023-2026, Friction = 5 bps)")
    print("=" * 110)
    print(df_table.to_string(index=False))
    print("=" * 110)

    # Export to markdown and JSON
    out_dir = Path("docs")
    out_dir.mkdir(parents=True, exist_ok=True)
    df_table.to_markdown(out_dir / "benchmark_comparison_table.md", index=False)
    with open(out_dir / "benchmark_comparison_table.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(
        "Table exported to docs/benchmark_comparison_table.md and docs/benchmark_comparison_table.json"
    )

    return df_table


if __name__ == "__main__":
    run_full_unified_benchmark()
