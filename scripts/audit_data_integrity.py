"""Argus Data Integrity Audit.

Inspects historical data and engineered features for all universe constituents:
- History span and sample count
- Missing day gaps
- Unadjusted corporate action price jumps (splits/bonuses)
- NaN/Inf rates across engineered feature families
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from argus_data.features.fractional_diff import fractional_diff_ffd
from argus_data.features.rough_vol import compute_rough_volatility_features
from argus_data.ingest.universe import NIFTY_50_SYMBOLS


@dataclass
class TickerAuditResult:
    """Audit result for a single ticker."""

    symbol: str
    bars_count: int
    start_date: str
    end_date: str
    max_gap_days: int
    split_anomaly_count: int
    nan_rate_pct: float
    status: str  # "PASS", "WARN", "FAIL"
    failure_reasons: list[str]


def audit_single_ticker(
    symbol: str,
    start_date: str = "2018-01-01",
    end_date: str = "2026-08-01",
    min_bars_threshold: int = 1200,
) -> tuple[TickerAuditResult, pd.DataFrame | None]:
    """Audit single ticker history and engineered feature pipeline.

    Args:
        symbol: Ticker symbol (e.g., 'RELIANCE.NS').
        start_date: Start date string.
        end_date: End date string.
        min_bars_threshold: Minimum expected trading bars.

    Returns:
        Tuple of (TickerAuditResult, DataFrame).
    """
    failure_reasons: list[str] = []

    try:
        t = yf.Ticker(symbol)
        df = t.history(start=start_date, end=end_date, interval="1d", auto_adjust=True, timeout=12)
    except Exception as e:
        return (
            TickerAuditResult(
                symbol=symbol,
                bars_count=0,
                start_date="N/A",
                end_date="N/A",
                max_gap_days=999,
                split_anomaly_count=0,
                nan_rate_pct=100.0,
                status="FAIL",
                failure_reasons=[f"Fetch error: {e!s}"],
            ),
            None,
        )

    if df is None or len(df) == 0:
        return (
            TickerAuditResult(
                symbol=symbol,
                bars_count=0,
                start_date="N/A",
                end_date="N/A",
                max_gap_days=999,
                split_anomaly_count=0,
                nan_rate_pct=100.0,
                status="FAIL",
                failure_reasons=["Empty history returned"],
            ),
            None,
        )

    df = df.rename(columns=str.lower)
    bars_count = len(df)
    start_dt = str(df.index[0].date())
    end_dt = str(df.index[-1].date())

    # 1. Bar count check
    if bars_count < min_bars_threshold:
        failure_reasons.append(f"Insufficient bars ({bars_count} < {min_bars_threshold})")

    # 2. Gaps check (consecutive calendar days between trading sessions)
    date_diffs = (df.index[1:] - df.index[:-1]).days
    max_gap = int(np.max(date_diffs)) if len(date_diffs) > 0 else 0
    # Over 10 consecutive calendar days without a trading bar indicates severe data hiatus
    if max_gap > 10:
        failure_reasons.append(f"Excessive trading gap ({max_gap} calendar days)")

    # 3. Unadjusted split/bonus anomaly check (|daily return| > 35%)
    close = df["close"]
    daily_rets = close.pct_change().dropna()
    anomalous_jumps = daily_rets[np.abs(daily_rets) > 0.35]
    split_anomaly_count = len(anomalous_jumps)
    if split_anomaly_count > 0:
        failure_reasons.append(f"Detected {split_anomaly_count} unadjusted split/jump anomalies")

    # 4. Feature engineering NaN rates
    total_feature_values = 0
    nan_feature_values = 0

    try:
        ffd_series = fractional_diff_ffd(close, d=0.4)
        nan_feature_values += int(ffd_series.isna().sum())
        total_feature_values += len(ffd_series)
    except Exception as e:
        failure_reasons.append(f"FFD computation failed: {e!s}")

    try:
        r_vol_df = compute_rough_volatility_features(close, window_days=60)
        nan_feature_values += int(r_vol_df.isna().sum().sum())
        total_feature_values += int(r_vol_df.size)
    except Exception as e:
        failure_reasons.append(f"Rough vol computation failed: {e!s}")

    nan_rate_pct = (
        float(nan_feature_values / total_feature_values * 100.0)
        if total_feature_values > 0
        else 100.0
    )
    if nan_rate_pct > 15.0:
        failure_reasons.append(f"High feature NaN rate ({nan_rate_pct:.1f}%)")

    # Status classification
    if len(failure_reasons) == 0:
        status = "PASS"
    elif bars_count >= min_bars_threshold and split_anomaly_count == 0 and nan_rate_pct <= 10.0:
        status = "WARN"
    else:
        status = "FAIL"

    return (
        TickerAuditResult(
            symbol=symbol,
            bars_count=bars_count,
            start_date=start_dt,
            end_date=end_dt,
            max_gap_days=max_gap,
            split_anomaly_count=split_anomaly_count,
            nan_rate_pct=nan_rate_pct,
            status=status,
            failure_reasons=failure_reasons,
        ),
        df,
    )


def run_full_universe_audit(
    symbols: list[str] | None = None,
    output_path: str = "docs/data_integrity_report.json",
) -> tuple[pd.DataFrame, list[str]]:
    """Run data integrity audit across universe symbols.

    Args:
        symbols: List of tickers (defaults to NIFTY_50_SYMBOLS).
        output_path: JSON report export path.

    Returns:
        Tuple of (Summary DataFrame, list of verified clean symbols).
    """
    if symbols is None:
        symbols = NIFTY_50_SYMBOLS

    print("=" * 95)
    print(f"ARGUS DATA INTEGRITY AUDIT: Auditing {len(symbols)} Constituents (2018-2026)")
    print("=" * 95)

    results: list[TickerAuditResult] = []
    clean_symbols: list[str] = []

    for idx, s in enumerate(symbols, start=1):
        print(f"[{idx:02d}/{len(symbols):02d}] Auditing {s:<16} ...", end="", flush=True)
        res, _ = audit_single_ticker(s)
        results.append(res)
        if res.status in ("PASS", "WARN"):
            clean_symbols.append(s)
        status_color = (
            "[OK - PASS]"
            if res.status == "PASS"
            else ("[WARN]" if res.status == "WARN" else "[FAIL]")
        )
        print(
            f" {status_color} ({res.bars_count} bars, Max Gap: {res.max_gap_days}d, NaNs: {res.nan_rate_pct:.1f}%)"
        )
        if res.failure_reasons:
            for r in res.failure_reasons:
                print(f"       -> {r}")

    # Summary table
    rows = []
    for r in results:
        rows.append(
            {
                "Symbol": r.symbol,
                "Bars": r.bars_count,
                "Start": r.start_date,
                "End": r.end_date,
                "Max Gap (d)": r.max_gap_days,
                "Split Anomalies": r.split_anomaly_count,
                "NaN %": round(r.nan_rate_pct, 2),
                "Status": r.status,
            }
        )
    df_summary = pd.DataFrame(rows)

    print("\n" + "=" * 95)
    print(
        f"AUDIT SUMMARY: {len(clean_symbols)} / {len(symbols)} Constituents PASSED Integrity Gate"
    )
    print("=" * 95)

    # Save JSON report
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    report_data: dict[str, Any] = {
        "audit_timestamp": str(pd.Timestamp.now()),
        "universe_size": len(symbols),
        "clean_universe_size": len(clean_symbols),
        "clean_symbols": clean_symbols,
        "results": [asdict(r) for r in results],
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"Report exported to: {out_file}")

    return df_summary, clean_symbols


if __name__ == "__main__":
    run_full_universe_audit()
