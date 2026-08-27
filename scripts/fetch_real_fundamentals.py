"""Fetch and Cache Real Fundamental Data for NIFTY 50 Equities via yfinance.

Pulls authentic institutional accounting and valuation metrics:
- Market Capitalization (INR Cr)
- Trailing P/E & Forward P/E
- Enterprise Value / EBITDA (EV/EBITDA)
- Price-to-Book (P/B)
- Dividend Yield (%)
- Return on Equity (ROE) & Return on Assets (ROA)
- Operating Margin & Profit Margin (%)
- Revenue Growth YoY (%)
- Total Debt / Equity Ratio
- Business Description & Sector Classification

Caches results to `data/fundamental_metrics.json` for deterministic, zero-latency access.
"""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yfinance as yf

# Key liquid constituents for the primary universe
PRIMARY_NIFTY_UNIVERSE = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "BHARTIARTL.NS",
    "LT.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "ITC.NS",
    "HINDUNILVR.NS",
    "AXISBANK.NS",
    "KOTAKBANK.NS",
    "SBIN.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "SUNPHARMA.NS",
    "TITAN.NS",
    "ULTRACEMCO.NS",
    "ASIANPAINT.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "TATASTEEL.NS",
    "M&M.NS",
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "COALINDIA.NS",
]


def fetch_ticker_fundamentals(symbol: str) -> dict[str, Any] | None:
    """Fetch verified fundamental metrics for a single ticker."""
    try:
        t = yf.Ticker(symbol)
        info = t.info
        if not info or "shortName" not in info:
            return None

        mcap = info.get("marketCap", 0) / 1e7 if info.get("marketCap") else 0.0
        trailing_pe = info.get("trailingPE")
        forward_pe = info.get("forwardPE")
        pb = info.get("priceToBook")
        ev_ebitda = info.get("enterpriseToEbitda")
        div_y = info.get("dividendYield", 0.0) * 100.0 if info.get("dividendYield") else 0.0
        roe = info.get("returnOnEquity", 0.0) * 100.0 if info.get("returnOnEquity") else 0.0
        roa = info.get("returnOnAssets", 0.0) * 100.0 if info.get("returnOnAssets") else 0.0
        op_margin = (
            info.get("operatingMargins", 0.0) * 100.0 if info.get("operatingMargins") else 0.0
        )
        profit_margin = info.get("profitMargins", 0.0) * 100.0 if info.get("profitMargins") else 0.0
        rev_growth = info.get("revenueGrowth", 0.0) * 100.0 if info.get("revenueGrowth") else 0.0
        de = info.get("debtToEquity", 0.0) / 100.0 if info.get("debtToEquity") else 0.0

        return {
            "symbol": symbol,
            "company_name": info.get("longName") or info.get("shortName") or symbol,
            "sector": info.get("sector", "General"),
            "industry": info.get("industry", "General"),
            "market_cap_inr_cr": round(float(mcap), 2),
            "pe_ratio": round(float(trailing_pe), 2) if trailing_pe else None,
            "forward_pe": round(float(forward_pe), 2) if forward_pe else None,
            "pb_ratio": round(float(pb), 2) if pb else None,
            "ev_ebitda": round(float(ev_ebitda), 2) if ev_ebitda else None,
            "dividend_yield": round(float(div_y), 2),
            "roe": round(float(roe), 2),
            "roa": round(float(roa), 2),
            "operating_margin": round(float(op_margin), 2),
            "net_margin": round(float(profit_margin), 2),
            "revenue_growth_yoy": round(float(rev_growth), 2),
            "debt_to_equity": round(float(de), 2),
            "business_summary": info.get("longBusinessSummary", "")[:300] + "...",
            "fetched_at": datetime.now(UTC).isoformat(),
        }
    except Exception as e:
        print(f"Error fetching {symbol}: {e}")
        return None


def fetch_and_cache_all_fundamentals(
    symbols: list[str] = PRIMARY_NIFTY_UNIVERSE,
    output_path: str = "data/fundamental_metrics.json",
) -> dict[str, Any]:
    """Fetch fundamentals for all symbols and write to cache JSON."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Fetching real fundamental data for {len(symbols)} NIFTY constituents...")
    results: dict[str, Any] = {}

    for idx, sym in enumerate(symbols, start=1):
        print(f" [{idx:02d}/{len(symbols):02d}] Fetching {sym:<16}...", end="", flush=True)
        data = fetch_ticker_fundamentals(sym)
        if data:
            results[sym] = data
            pe_str = f"P/E: {data['pe_ratio']}x" if data["pe_ratio"] else "P/E: N/A"
            roe_str = f"ROE: {data['roe']}%"
            print(f" [OK] ({data['company_name'][:25]:<25} | {pe_str} | {roe_str})")
        else:
            print(" [SKIPPED/FAILED]")
        time.sleep(0.3)

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {len(results)} verified fundamental profiles to {out_file}")
    return results


if __name__ == "__main__":
    fetch_and_cache_all_fundamentals()
