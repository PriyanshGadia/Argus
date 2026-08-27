"""NSE Bhavcopy ingestion parser for Indian equity daily settlement data."""

from pathlib import Path
from typing import NamedTuple

import pandas as pd


class BhavcopyRecord(NamedTuple):
    """Parsed daily bhavcopy summary."""

    trade_date: pd.Timestamp
    equity_count: int
    data: pd.DataFrame


def parse_nse_bhavcopy_csv(file_path: str | Path) -> BhavcopyRecord:
    """Parse a downloaded NSE daily bhavcopy CSV file.

    Handles both legacy NSE bhavcopy format and the new standardized UDiFF format:
    - Legacy: SYMBOL, SERIES, OPEN, HIGH, LOW, CLOSE, LAST, PREVCLOSE, TOTTRDQTY, TOTTRDVAL, TIMESTAMP, TOTALTRADES, ISIN
    - UDiFF: TradDt, BizDt, Sgmt, Src, FinInstrmTp, FinInstrmId, ISIN, TckrSymb, SctySrs, OpnPric, HghPric, LwPric, ClsPric, LastPric, PrvsClsgPric, TtlTradgVol, TtlTrfVal, TtlNbOfTxsExctd

    Filters to Equity ('EQ' series) securities only.

    Args:
        file_path: Path to the CSV file.

    Returns:
        BhavcopyRecord containing trade date and normalized DataFrame.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Bhavcopy file not found: {file_path}")

    df = pd.read_csv(path)
    df.columns = [c.strip().upper() for c in df.columns]

    # Detect format
    if "SYMBOL" in df.columns and "SERIES" in df.columns:
        # Legacy format
        eq_df = df[df["SERIES"] == "EQ"].copy()
        trade_date = pd.to_datetime(eq_df["TIMESTAMP"].iloc[0], format="%d-%b-%Y", utc=True)

        normalized = pd.DataFrame()
        normalized["symbol"] = eq_df["SYMBOL"].str.strip()
        normalized["open"] = eq_df["OPEN"].astype(float)
        normalized["high"] = eq_df["HIGH"].astype(float)
        normalized["low"] = eq_df["LOW"].astype(float)
        normalized["close"] = eq_df["CLOSE"].astype(float)
        normalized["volume"] = eq_df["TOTTRDQTY"].astype(int)
        normalized["prev_close"] = eq_df["PREVCLOSE"].astype(float)
        normalized["trades"] = (
            eq_df["TOTALTRADES"].astype(int) if "TOTALTRADES" in eq_df.columns else 0
        )
        normalized["isin"] = eq_df["ISIN"].str.strip() if "ISIN" in eq_df.columns else None
        normalized["time"] = trade_date

    elif "TCKRSYMB" in df.columns and "SCTYSRS" in df.columns:
        # UDiFF format
        eq_df = df[df["SCTYSRS"] == "EQ"].copy()
        trade_date = pd.to_datetime(eq_df["TRADDT"].iloc[0], utc=True)

        normalized = pd.DataFrame()
        normalized["symbol"] = eq_df["TCKRSYMB"].str.strip()
        normalized["open"] = eq_df["OPNPRIC"].astype(float)
        normalized["high"] = eq_df["HGHPRIC"].astype(float)
        normalized["low"] = eq_df["LWPRIC"].astype(float)
        normalized["close"] = eq_df["CLSPRIC"].astype(float)
        normalized["volume"] = eq_df["TTLTRADGVOL"].astype(int)
        normalized["prev_close"] = eq_df["PRVSCLSGPRIC"].astype(float)
        normalized["trades"] = (
            eq_df["TTLNBOTXSEXCTD"].astype(int) if "TTLNBOTXSEXCTD" in eq_df.columns else 0
        )
        normalized["isin"] = eq_df["ISIN"].str.strip() if "ISIN" in eq_df.columns else None
        normalized["time"] = trade_date
    else:
        raise ValueError(f"Unrecognized Bhavcopy format in {file_path}")

    normalized = normalized.set_index(["time", "symbol"])

    return BhavcopyRecord(
        trade_date=trade_date,
        equity_count=len(normalized),
        data=normalized,
    )
