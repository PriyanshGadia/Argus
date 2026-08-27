"""yfinance market data ingestion feed with caching and point-in-time formatting."""

from datetime import datetime
from typing import NamedTuple

import pandas as pd
import yfinance as yf


class MarketDataBatch(NamedTuple):
    """Normalized batch of OHLCV market data."""

    symbol: str
    exchange: str
    data: (
        pd.DataFrame
    )  # Columns: open, high, low, close, volume, adj_close (indexed by UTC Datetime)


def fetch_yfinance_ohlcv(
    symbol: str,
    exchange: str = "NSE",
    start_date: str | datetime = "2020-01-01",
    end_date: str | datetime | None = None,
    interval: str = "1d",
) -> MarketDataBatch:
    """Fetch and normalize historical OHLCV data from Yahoo Finance.

    Appends exchange suffix if necessary (e.g. '.NS' for NSE equities).

    Args:
        symbol: Ticker symbol (e.g. 'RELIANCE', 'TCS', 'BTC-USD', 'SPY').
        exchange: Exchange identifier ('NSE', 'BSE', 'CRYPTO', 'US').
        start_date: Start date string or datetime.
        end_date: End date string or datetime (defaults to now).
        interval: Data interval ('1d', '1h', '5m').

    Returns:
        MarketDataBatch with clean, UTC-normalized OHLCV DataFrame.
    """
    yf_ticker = symbol
    if exchange == "NSE" and not symbol.endswith(".NS") and not symbol.startswith("^"):
        yf_ticker = f"{symbol}.NS"
    elif exchange == "BSE" and not symbol.endswith(".BO") and not symbol.startswith("^"):
        yf_ticker = f"{symbol}.BO"

    ticker = yf.Ticker(yf_ticker)
    df = ticker.history(
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=False,
    )

    if df.empty:
        raise ValueError(
            f"No data returned from yfinance for {yf_ticker} ({start_date} to {end_date})"
        )

    # Standardize columns to lower-case
    normalized = pd.DataFrame(index=pd.to_datetime(df.index, utc=True))
    normalized["open"] = df["Open"].astype(float)
    normalized["high"] = df["High"].astype(float)
    normalized["low"] = df["Low"].astype(float)
    normalized["close"] = df["Close"].astype(float)
    normalized["volume"] = df["Volume"].fillna(0).astype(int)
    normalized["adj_close"] = (
        df["Adj Close"].astype(float) if "Adj Close" in df.columns else df["Close"].astype(float)
    )

    # Drop any corrupt rows
    normalized = normalized.dropna(subset=["close"])

    return MarketDataBatch(
        symbol=symbol,
        exchange=exchange,
        data=normalized,
    )


def fetch_universe_ohlcv(
    symbols: list[str],
    exchange: str = "NSE",
    start_date: str = "2020-01-01",
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch multi-asset OHLCV dataset for a cross-sectional universe.

    Args:
        symbols: List of tickers.
        exchange: Exchange identifier.
        start_date: Start date string.
        end_date: End date string.

    Returns:
        Dictionary mapping symbol -> OHLCV DataFrame.
    """
    universe_data: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            batch = fetch_yfinance_ohlcv(
                symbol=sym,
                exchange=exchange,
                start_date=start_date,
                end_date=end_date,
            )
            universe_data[sym] = batch.data
        except Exception as e:
            print(f"Warning: Failed to fetch {sym} ({exchange}): {e}")

    return universe_data
