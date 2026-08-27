"""Market Universe Definitions and Asset Class Catalog.

Provides standard constituent lists and sector taxonomy for:
- NIFTY 50 (Large-Cap NSE Benchmark)
- NIFTY 200 (Large & Mid-Cap Cross-Sectional Universe)
- Liquid Top Crypto Assets (Binance / Yahoo Finance)
"""

from typing import NamedTuple


class UniverseAsset(NamedTuple):
    """Metadata for a constituent asset in a trading universe."""

    symbol: str
    name: str
    sector: str
    exchange: str = "NSE"
    currency: str = "INR"


# NIFTY 50 Heavyweights across core sectors
NIFTY_50_UNIVERSE: list[UniverseAsset] = [
    UniverseAsset("RELIANCE.NS", "Reliance Industries Ltd", "Energy"),
    UniverseAsset("TCS.NS", "Tata Consultancy Services Ltd", "Technology"),
    UniverseAsset("HDFCBANK.NS", "HDFC Bank Ltd", "Financials"),
    UniverseAsset("INFY.NS", "Infosys Ltd", "Technology"),
    UniverseAsset("ICICIBANK.NS", "ICICI Bank Ltd", "Financials"),
    UniverseAsset("BHARTIARTL.NS", "Bharti Airtel Ltd", "Telecom"),
    UniverseAsset("SBIN.NS", "State Bank of India", "Financials"),
    UniverseAsset("ITC.NS", "ITC Ltd", "Consumer"),
    UniverseAsset("LT.NS", "Larsen & Toubro Ltd", "Industrials"),
    UniverseAsset("KOTAKBANK.NS", "Kotak Mahindra Bank Ltd", "Financials"),
    UniverseAsset("HINDUNILVR.NS", "Hindustan Unilever Ltd", "Consumer"),
    UniverseAsset("AXISBANK.NS", "Axis Bank Ltd", "Financials"),
    UniverseAsset("BAJFINANCE.NS", "Bajaj Finance Ltd", "Financials"),
    UniverseAsset("MARUTI.NS", "Maruti Suzuki India Ltd", "Automobile"),
    UniverseAsset("SUNPHARMA.NS", "Sun Pharmaceutical Industries Ltd", "Healthcare"),
    UniverseAsset("TATAMOTORS.NS", "Tata Motors Ltd", "Automobile"),
    UniverseAsset("NTPC.NS", "NTPC Ltd", "Utilities"),
    UniverseAsset("ONGC.NS", "Oil & Natural Gas Corporation Ltd", "Energy"),
    UniverseAsset("TITAN.NS", "Titan Company Ltd", "Consumer"),
    UniverseAsset("POWERGRID.NS", "Power Grid Corporation of India Ltd", "Utilities"),
    UniverseAsset("ADANIENT.NS", "Adani Enterprises Ltd", "Metals & Mining"),
    UniverseAsset("ADANIPORTS.NS", "Adani Ports and SEZ Ltd", "Industrials"),
    UniverseAsset("TATASTEEL.NS", "Tata Steel Ltd", "Metals & Mining"),
    UniverseAsset("COALINDIA.NS", "Coal India Ltd", "Energy"),
    UniverseAsset("ASIANPAINT.NS", "Asian Paints Ltd", "Consumer"),
    UniverseAsset("HCLTECH.NS", "HCL Technologies Ltd", "Technology"),
    UniverseAsset("BAJAJFINSV.NS", "Bajaj Finserv Ltd", "Financials"),
    UniverseAsset("M&M.NS", "Mahindra & Mahindra Ltd", "Automobile"),
    UniverseAsset("JSWSTEEL.NS", "JSW Steel Ltd", "Metals & Mining"),
    UniverseAsset("TECHM.NS", "Tech Mahindra Ltd", "Technology"),
    UniverseAsset("WIPRO.NS", "Wipro Ltd", "Technology"),
    UniverseAsset("NESTLEIND.NS", "Nestle India Ltd", "Consumer"),
    UniverseAsset("GRASIM.NS", "Grasim Industries Ltd", "Materials"),
    UniverseAsset("ULTRACEMCO.NS", "UltraTech Cement Ltd", "Materials"),
    UniverseAsset("CIPLA.NS", "Cipla Ltd", "Healthcare"),
    UniverseAsset("DRREDDY.NS", "Dr. Reddy's Laboratories Ltd", "Healthcare"),
    UniverseAsset("EICHERMOT.NS", "Eicher Motors Ltd", "Automobile"),
    UniverseAsset("BRITANNIA.NS", "Britannia Industries Ltd", "Consumer"),
    UniverseAsset("HEROMOTOCO.NS", "Hero MotoCorp Ltd", "Automobile"),
    UniverseAsset("APOLLOHOSP.NS", "Apollo Hospitals Enterprise Ltd", "Healthcare"),
    UniverseAsset("DIVISLAB.NS", "Divi's Laboratories Ltd", "Healthcare"),
    UniverseAsset("INDUSINDBK.NS", "IndusInd Bank Ltd", "Financials"),
    UniverseAsset("HINDALCO.NS", "Hindalco Industries Ltd", "Metals & Mining"),
    UniverseAsset("TATACONSUM.NS", "Tata Consumer Products Ltd", "Consumer"),
    UniverseAsset("BPCL.NS", "Bharat Petroleum Corporation Ltd", "Energy"),
    UniverseAsset("SHRIRAMFIN.NS", "Shriram Finance Ltd", "Financials"),
    UniverseAsset("SBILIFE.NS", "SBI Life Insurance Company Ltd", "Financials"),
    UniverseAsset("HDFCLIFE.NS", "HDFC Life Insurance Company Ltd", "Financials"),
    UniverseAsset("BEL.NS", "Bharat Electronics Ltd", "Industrials"),
    UniverseAsset("TRENT.NS", "Trent Ltd", "Consumer"),
]

# Liquid Crypto Universe (USD / USDT quoted)
CRYPTO_UNIVERSE: list[UniverseAsset] = [
    UniverseAsset("BTC-USD", "Bitcoin", "Layer1", exchange="CRYPTO", currency="USD"),
    UniverseAsset("ETH-USD", "Ethereum", "Layer1", exchange="CRYPTO", currency="USD"),
    UniverseAsset("SOL-USD", "Solana", "Layer1", exchange="CRYPTO", currency="USD"),
    UniverseAsset("BNB-USD", "BNB", "Exchange", exchange="CRYPTO", currency="USD"),
    UniverseAsset("ADA-USD", "Cardano", "Layer1", exchange="CRYPTO", currency="USD"),
    UniverseAsset("XRP-USD", "Ripple", "Payments", exchange="CRYPTO", currency="USD"),
    UniverseAsset("AVAX-USD", "Avalanche", "Layer1", exchange="CRYPTO", currency="USD"),
    UniverseAsset("LINK-USD", "Chainlink", "Oracles", exchange="CRYPTO", currency="USD"),
]

# Constituent ticker symbol lists for fast lookup
NIFTY_50_SYMBOLS: list[str] = [a.symbol for a in NIFTY_50_UNIVERSE]
CRYPTO_SYMBOLS: list[str] = [a.symbol for a in CRYPTO_UNIVERSE]


def get_universe(name: str = "NIFTY_50") -> list[UniverseAsset]:
    """Retrieve catalog of assets for a named universe.

    Args:
        name: One of 'NIFTY_50', 'NIFTY_10', 'CRYPTO', 'CROSS_ASSET'.

    Returns:
        List of UniverseAsset records.
    """
    normalized = name.upper().strip()
    if normalized in ("NIFTY_50", "NSE50"):
        return NIFTY_50_UNIVERSE
    elif normalized in ("NIFTY_10", "NSE10", "BLUECHIPS"):
        return NIFTY_50_UNIVERSE[:10]
    elif normalized in ("CRYPTO", "CRYPTO_8"):
        return CRYPTO_UNIVERSE
    elif normalized in ("CROSS_ASSET", "ALL"):
        return NIFTY_50_UNIVERSE[:10] + CRYPTO_UNIVERSE[:4]
    else:
        raise ValueError(
            f"Unknown universe '{name}'. Supported: NIFTY_50, NIFTY_10, CRYPTO, CROSS_ASSET"
        )
