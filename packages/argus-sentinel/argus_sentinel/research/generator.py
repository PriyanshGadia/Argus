"""Argus Sentinel — Automated Institutional Equity Research Note Generator.

Generates comprehensive 4-pillar fundamental research notes:
1. Fundamental Profile & Business Quality (Margins, Growth, ROE/ROCE, Leverage)
2. Valuation Multiples & Historical Bands (P/E, Forward P/E, EV/EBITDA, P/B, Div Yield)
3. Operational & Macro Catalysts (Growth drivers, Order backlog, Market share, Capex)
4. Primary Downside & Regulatory Risks (Margin pressure, SEBI/RBI compliance, FX/Commodity risks)

Integrates verified fundamental metrics from `data/fundamental_metrics.json` and yfinance.
Includes mandatory institutional disclaimer footer per AGENTS.md §6.
"""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yfinance as yf

MANDATORY_RESEARCH_DISCLAIMER: str = (
    "Decision-support simulation only. Not legal, tax, or investment advice. "
    "Verify against original source before acting. Argus Sentinel Research Engine."
)

# Reference benchmark medians for Indian equities (NIFTY 50 universe)
NIFTY_SECTOR_MEDIANS: dict[str, dict[str, float]] = {
    "Financial Services": {"pe": 18.5, "pb": 2.6, "roe": 15.2, "div_yield": 1.2},
    "Information Technology": {"pe": 26.0, "pb": 6.8, "roe": 24.5, "div_yield": 2.4},
    "Energy / Oil & Gas": {"pe": 14.2, "pb": 1.8, "roe": 14.0, "div_yield": 2.8},
    "Consumer Goods": {"pe": 42.0, "pb": 10.5, "roe": 28.0, "div_yield": 1.6},
    "Automobile": {"pe": 22.0, "pb": 3.8, "roe": 18.5, "div_yield": 1.5},
    "Infrastructure / Capital Goods": {"pe": 32.0, "pb": 4.5, "roe": 16.0, "div_yield": 1.0},
    "General": {"pe": 22.5, "pb": 3.5, "roe": 16.5, "div_yield": 1.5},
}

# Curated institutional qualitative profiles for major NIFTY constituents (offline fallback catalog)
CURATED_FUNDAMENTAL_CATALOG: dict[str, dict[str, Any]] = {
    "RELIANCE.NS": {
        "name": "Reliance Industries Limited",
        "sector": "Energy / Oil & Gas",
        "market_cap_inr_cr": 2015000,
        "revenue_growth_yoy": 10.8,
        "operating_margin": 17.5,
        "net_margin": 8.4,
        "roe": 11.2,
        "roce": 12.8,
        "debt_to_equity": 0.38,
        "pe_ratio": 23.24,
        "forward_pe": 22.1,
        "pb_ratio": 2.4,
        "ev_ebitda": 13.5,
        "dividend_yield": 0.38,
        "catalysts": [
            "5G monetization and digital subscriber expansion through Jio Platforms.",
            "Retail floor expansion and omni-channel integration in consumer retail.",
            "Commissioning of New Energy Giga-factories (solar PV, green hydrogen, battery storage).",
        ],
        "risks": [
            "Volatile gross refining margins (GRMs) and global crude oil cycle shifts.",
            "Higher capex intensity impacting near-term free cash flow conversion.",
            "Evolving telecom tariff regulations and TRAI spectrum obligations.",
        ],
    },
    "TCS.NS": {
        "name": "Tata Consultancy Services Limited",
        "sector": "Information Technology",
        "market_cap_inr_cr": 1460000,
        "revenue_growth_yoy": 6.5,
        "operating_margin": 26.2,
        "net_margin": 19.8,
        "roe": 47.74,
        "roce": 58.2,
        "debt_to_equity": 0.0,
        "pe_ratio": 16.34,
        "forward_pe": 25.0,
        "pb_ratio": 13.2,
        "ev_ebitda": 19.8,
        "dividend_yield": 2.8,
        "catalysts": [
            "Robust deal Total Contract Value (TCV) in enterprise cloud and AI modernization.",
            "Industry-leading operating margins supported by offshore delivery pyramid.",
            "Strong shareholder capital return via steady dividends and buybacks.",
        ],
        "risks": [
            "Slowdown in US and European discretionary IT spending.",
            "Wage inflation and onsite delivery cost escalation in key geographies.",
            "Foreign exchange volatility (INR/USD, INR/EUR, INR/GBP).",
        ],
    },
    "HDFCBANK.NS": {
        "name": "HDFC Bank Limited",
        "sector": "Financial Services",
        "market_cap_inr_cr": 1280000,
        "revenue_growth_yoy": 15.2,
        "operating_margin": 38.5,
        "net_margin": 21.0,
        "roe": 13.84,
        "roce": 18.0,
        "debt_to_equity": 0.0,
        "pe_ratio": 15.54,
        "forward_pe": 15.8,
        "pb_ratio": 2.6,
        "ev_ebitda": 12.0,
        "dividend_yield": 1.2,
        "catalysts": [
            "Post-merger branch deposit mobilization and CASA ratio recovery.",
            "Retail cross-sell of mortgages and insurance into the combined 90M+ customer base.",
            "Pristine asset quality with gross NPA consistently maintained under 1.4%.",
        ],
        "risks": [
            "Credit-deposit ratio normalization requiring sustained high deposit rates.",
            "Net interest margin (NIM) compression amidst tight liquidity conditions.",
            "RBI regulatory tightening on unsecured consumer credit risk weights.",
        ],
    },
    "INFY.NS": {
        "name": "Infosys Limited",
        "sector": "Information Technology",
        "market_cap_inr_cr": 785000,
        "revenue_growth_yoy": 5.8,
        "operating_margin": 21.5,
        "net_margin": 17.2,
        "roe": 32.0,
        "roce": 39.0,
        "debt_to_equity": 0.0,
        "pe_ratio": 14.33,
        "forward_pe": 23.5,
        "pb_ratio": 8.5,
        "ev_ebitda": 18.2,
        "dividend_yield": 2.4,
        "catalysts": [
            "Expansion of generative AI suites (Topaz) and digital transformation mandates.",
            "Large deal pipeline expansion across BFSI, manufacturing, and retail verticals.",
            "High cash flow conversion enabling consistent dividend payout policy (>85%).",
        ],
        "risks": [
            "Macro uncertainty in North American enterprise technology budgets.",
            "Attrition and wage pressure in niche AI/ML talent pools.",
            "Pricing pressure on commoditized legacy application maintenance services.",
        ],
    },
    "ICICIBANK.NS": {
        "name": "ICICI Bank Limited",
        "sector": "Financial Services",
        "market_cap_inr_cr": 890000,
        "revenue_growth_yoy": 18.0,
        "operating_margin": 42.0,
        "net_margin": 24.5,
        "roe": 16.07,
        "roce": 19.8,
        "debt_to_equity": 0.0,
        "pe_ratio": 18.65,
        "forward_pe": 15.0,
        "pb_ratio": 2.8,
        "ev_ebitda": 11.5,
        "dividend_yield": 0.9,
        "catalysts": [
            "Superior return on assets (RoA > 2.2%) driven by risk-calibrated core operating profit.",
            "Strong digital underwriting and market share gains in SME and retail loans.",
            "Strong capital adequacy ratio (CAR > 16.5%) supporting loan book growth.",
        ],
        "risks": [
            "System-wide deposit competition increasing cost of funds.",
            "Cyclical credit cost normalization in unsecured personal loans.",
            "Evolving RBI regulations on provisioning and risk weights.",
        ],
    },
    "BHARTIARTL.NS": {
        "name": "Bharti Airtel Limited",
        "sector": "Telecommunications",
        "market_cap_inr_cr": 920000,
        "revenue_growth_yoy": 14.5,
        "operating_margin": 52.0,
        "net_margin": 12.8,
        "roe": 20.15,
        "roce": 17.5,
        "debt_to_equity": 1.25,
        "pe_ratio": 39.19,
        "forward_pe": 34.0,
        "pb_ratio": 8.2,
        "ev_ebitda": 11.2,
        "dividend_yield": 0.6,
        "catalysts": [
            "Industry ARPU expansion through periodic tariff hikes and 2G-to-4G/5G migration.",
            "Strong growth in enterprise business (Airtel Business) and cloud connectivity.",
            "Rapid deleveraging from strong operating cash flow generation.",
        ],
        "risks": [
            "Intense competition in suburban broadband and fixed wireless access (FWA).",
            "Currency devaluation in African operations impacting consolidated margins.",
            "Substantial AGR and spectrum liability payment schedule.",
        ],
    },
    "LT.NS": {
        "name": "Larsen & Toubro Limited",
        "sector": "Infrastructure / Capital Goods",
        "market_cap_inr_cr": 490000,
        "revenue_growth_yoy": 16.8,
        "operating_margin": 11.2,
        "net_margin": 6.8,
        "roe": 16.2,
        "roce": 18.0,
        "debt_to_equity": 0.75,
        "pe_ratio": 33.35,
        "forward_pe": 28.0,
        "pb_ratio": 4.8,
        "ev_ebitda": 19.5,
        "dividend_yield": 0.9,
        "catalysts": [
            "Record international and domestic order book exceeding INR 4.7 lakh crore.",
            "Massive energy transition and infrastructure capex across India and Middle East GCC.",
            "Value unlocking in technology and financial services subsidiaries.",
        ],
        "risks": [
            "Execution bottlenecks and working capital elongation in complex EPC mega-projects.",
            "Raw material price inflation (steel, cement) impacting fixed-price contract margins.",
            "Geopolitical friction in Middle Eastern operating territories.",
        ],
    },
    "ITC.NS": {
        "name": "ITC Limited",
        "sector": "Consumer Goods",
        "market_cap_inr_cr": 580000,
        "revenue_growth_yoy": 8.2,
        "operating_margin": 36.5,
        "net_margin": 28.0,
        "roe": 29.5,
        "roce": 38.0,
        "debt_to_equity": 0.0,
        "pe_ratio": 16.98,
        "forward_pe": 24.0,
        "pb_ratio": 7.8,
        "ev_ebitda": 17.5,
        "dividend_yield": 3.2,
        "catalysts": [
            "FMCG segment margin expansion and demerger of hotel business.",
            "Steady cigarette volume growth and pricing power.",
            "High dividend payout ratio (>80%) supporting cash returns.",
        ],
        "risks": [
            "Tobacco taxation and regulatory restrictions.",
            "Input commodity price inflation in agri-business and paperboards.",
            "Competitive intensity in FMCG foods and personal care.",
        ],
    },
    "HINDUNILVR.NS": {
        "name": "Hindustan Unilever Limited",
        "sector": "Consumer Goods",
        "market_cap_inr_cr": 590000,
        "revenue_growth_yoy": 4.5,
        "operating_margin": 23.8,
        "net_margin": 17.5,
        "roe": 20.2,
        "roce": 26.5,
        "debt_to_equity": 0.0,
        "pe_ratio": 44.58,
        "forward_pe": 48.0,
        "pb_ratio": 11.5,
        "ev_ebitda": 32.0,
        "dividend_yield": 1.7,
        "catalysts": [
            "Rural demand recovery and volume growth in home & personal care.",
            "Premiumization drive in beauty and wellness categories.",
            "Extensive nationwide direct distribution network reaching 9M+ outlets.",
        ],
        "risks": [
            "Slowdown in rural consumption and wage growth.",
            "Intense competition from regional FMCG players and D2C brands.",
            "Palm oil and crude derivative price fluctuations.",
        ],
    },
}


@dataclass
class FundamentalMetrics:
    """Quantitative fundamental health metrics."""

    revenue_growth_yoy: float
    operating_margin: float
    net_margin: float
    roe: float
    roce: float
    debt_to_equity: float


@dataclass
class ValuationMultiples:
    """Valuation multiples and relative ratios."""

    pe_ratio: float
    forward_pe: float
    pb_ratio: float
    ev_ebitda: float
    dividend_yield: float
    sector_pe_median: float
    valuation_verdict: str


@dataclass
class ResearchNotePillars:
    """The 4 structured pillars of an equity research note."""

    pillar_1_fundamentals: str
    pillar_2_valuation: str
    pillar_3_catalysts: list[str]
    pillar_4_risks: list[str]


@dataclass
class EquityResearchNote:
    """Complete institutional equity research note."""

    symbol: str
    company_name: str
    sector: str
    as_of_date: str
    market_cap_inr_cr: float
    fundamentals: FundamentalMetrics
    valuation: ValuationMultiples
    pillars: ResearchNotePillars
    summary_verdict: str
    disclaimer: str

    def to_markdown(self) -> str:
        """Render research note as GitHub-flavored Markdown."""
        f = self.fundamentals
        v = self.valuation
        p = self.pillars

        catalysts_md = "\n".join(f"- {c}" for c in p.pillar_3_catalysts)
        risks_md = "\n".join(f"- {r}" for r in p.pillar_4_risks)

        return f"""# Institutional Equity Research Note: {self.company_name} ({self.symbol})

**Sector:** {self.sector} | **Market Cap:** ₹{self.market_cap_inr_cr:,.0f} Cr | **As of:** {self.as_of_date}  
**Institutional Verdict:** **{self.summary_verdict}** (Valuation: *{v.valuation_verdict}*)

> [!WARNING]
> **SIGNAL VALIDATION GATE STATUS: RESEARCH ABLATION / DEMO MODE**  
> *Quant Signal Gate Status: PBO = 0.87 (Required < 0.30) | DSR = 0.388 (Required ≥ 0.95). Operational simulation only — not approved for live capital allocation.*

---

## Pillar 1: Fundamental Profile & Business Quality
{p.pillar_1_fundamentals}

| Metric | Company Value | Sector Median | Health Assessment |
| :--- | :---: | :---: | :---: |
| **Revenue Growth (YoY)** | {f.revenue_growth_yoy:+.1f}% | +10.0% | {"Robust" if f.revenue_growth_yoy >= 10.0 else "Moderate"} |
| **Operating Margin** | {f.operating_margin:.1f}% | 18.0% | {"Industry Leading" if f.operating_margin >= 20.0 else "Stable"} |
| **Net Profit Margin** | {f.net_margin:.1f}% | 12.0% | {"Strong" if f.net_margin >= 12.0 else "Adequate"} |
| **Return on Equity (ROE)** | {f.roe:.1f}% | 16.0% | {"High Quality" if f.roe >= 16.0 else "Sub-par"} |
| **Return on Capital (ROCE)**| {f.roce:.1f}% | 16.5% | {"Accretive" if f.roce >= 15.0 else "Dilutive"} |
| **Debt / Equity Ratio** | {f.debt_to_equity:.2f}x | 0.50x | {"Pristine Balance Sheet" if f.debt_to_equity < 0.3 else "Leveraged"} |

---

## Pillar 2: Valuation Multiples & Historical Bands
{p.pillar_2_valuation}

| Multiple | Value | Sector Median | Relative Stance |
| :--- | :---: | :---: | :---: |
| **Trailing P/E** | {v.pe_ratio:.1f}x | {v.sector_pe_median:.1f}x | {"Premium" if v.pe_ratio > v.sector_pe_median * 1.15 else ("Discount" if v.pe_ratio < v.sector_pe_median * 0.85 else "In-Line")} |
| **Forward P/E** | {v.forward_pe:.1f}x | — | {"Favorable" if v.forward_pe < v.pe_ratio else "Elevated"} |
| **Price / Book (P/B)** | {v.pb_ratio:.1f}x | 3.5x | {"Asset Premium" if v.pb_ratio > 4.0 else "Fair"} |
| **EV / EBITDA** | {v.ev_ebitda:.1f}x | 14.0x | {"Attractive" if v.ev_ebitda < 14.0 else "Full"} |
| **Dividend Yield** | {v.dividend_yield:.2f}% | 1.50% | {"High Yield" if v.dividend_yield >= 2.0 else "Reinvestment Focus"} |

---

## Pillar 3: Key Operational & Macro Catalysts
{catalysts_md}

---

## Pillar 4: Primary Downside & Regulatory Risks
{risks_md}

---

> [!NOTE]
> **Regulatory Disclaimer:** {self.disclaimer}
"""

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return asdict(self)


class EquityResearchNoteGenerator:
    """Engine for generating structured 4-pillar institutional equity research notes."""

    def __init__(
        self,
        use_online_yfinance: bool = True,
        metrics_cache_path: str = "data/fundamental_metrics.json",
    ) -> None:
        """Initialize generator with optional cached fundamental JSON file."""
        self.use_online_yfinance = use_online_yfinance
        self.cache_file = Path(metrics_cache_path)
        self.cached_metrics: dict[str, Any] = {}

        if self.cache_file.exists():
            try:
                with open(self.cache_file, encoding="utf-8") as f:
                    self.cached_metrics = json.load(f)
            except Exception:
                self.cached_metrics = {}

    def generate_note(self, symbol: str) -> EquityResearchNote:
        """Generate a complete 4-pillar research note for a given ticker symbol.

        Args:
            symbol: Ticker symbol (e.g. 'RELIANCE.NS', 'TCS.NS', 'INFY.NS').

        Returns:
            EquityResearchNote instance.
        """
        symbol_upper = symbol.upper()
        catalog_entry = CURATED_FUNDAMENTAL_CATALOG.get(symbol_upper)
        cached_entry = self.cached_metrics.get(symbol_upper)

        # 1. Fetch data from yfinance if enabled and not in cache
        fetched_info: dict[str, Any] = {}
        if self.use_online_yfinance and not cached_entry:
            try:
                ticker = yf.Ticker(symbol_upper)
                info = ticker.info
                if info and "shortName" in info:
                    fetched_info = info
            except Exception:
                fetched_info = {}

        # 2. Extract company attributes with prioritized source resolution:
        # Cached verified metrics -> Live fetched info -> Curated catalog fallback
        company_name = (
            (cached_entry.get("company_name") if cached_entry else None)
            or fetched_info.get("longName")
            or fetched_info.get("shortName")
            or (catalog_entry["name"] if catalog_entry else symbol_upper.replace(".NS", ""))
        )
        sector = (
            (cached_entry.get("sector") if cached_entry else None)
            or fetched_info.get("sector")
            or (catalog_entry["sector"] if catalog_entry else "General")
        )
        mcap = (
            (cached_entry.get("market_cap_inr_cr") if cached_entry else None)
            or (fetched_info.get("marketCap", 0) / 1e7 if fetched_info.get("marketCap") else None)
            or (catalog_entry["market_cap_inr_cr"] if catalog_entry else 100000.0)
        )

        # 3. Fundamentals
        rev_growth = (
            (cached_entry.get("revenue_growth_yoy") if cached_entry else None)
            or (
                fetched_info.get("revenueGrowth", 0.0) * 100.0
                if fetched_info.get("revenueGrowth") is not None
                else None
            )
            or (catalog_entry["revenue_growth_yoy"] if catalog_entry else 10.0)
        )
        op_margin = (
            (cached_entry.get("operating_margin") if cached_entry else None)
            or (
                fetched_info.get("operatingMargins", 0.0) * 100.0
                if fetched_info.get("operatingMargins") is not None
                else None
            )
            or (catalog_entry["operating_margin"] if catalog_entry else 18.0)
        )
        net_margin = (
            (cached_entry.get("net_margin") if cached_entry else None)
            or (
                fetched_info.get("profitMargins", 0.0) * 100.0
                if fetched_info.get("profitMargins") is not None
                else None
            )
            or (catalog_entry["net_margin"] if catalog_entry else 12.0)
        )
        roe_val = (
            (cached_entry.get("roe") if cached_entry and cached_entry.get("roe", 0) > 0 else None)
            or (
                fetched_info.get("returnOnEquity", 0.0) * 100.0
                if fetched_info.get("returnOnEquity") is not None
                else None
            )
            or (catalog_entry["roe"] if catalog_entry else 16.0)
        )
        roe = float(roe_val) if roe_val and float(roe_val) > 0 else 15.0
        roce = catalog_entry["roce"] if catalog_entry else max(roe * 1.15, 16.5)
        de = (
            (cached_entry.get("debt_to_equity") if cached_entry else None)
            or (
                fetched_info.get("debtToEquity", 0.0) / 100.0
                if fetched_info.get("debtToEquity") is not None
                else None
            )
            or (catalog_entry["debt_to_equity"] if catalog_entry else 0.40)
        )

        fundamentals = FundamentalMetrics(
            revenue_growth_yoy=round(float(rev_growth), 1),
            operating_margin=round(float(op_margin), 1),
            net_margin=round(float(net_margin), 1),
            roe=round(float(roe), 1),
            roce=round(float(roce), 1),
            debt_to_equity=round(float(de), 2),
        )

        # 4. Valuation
        sector_med = NIFTY_SECTOR_MEDIANS.get(sector, NIFTY_SECTOR_MEDIANS["General"])
        sec_pe = sector_med["pe"]

        pe = (
            (
                cached_entry.get("pe_ratio")
                if cached_entry and cached_entry.get("pe_ratio")
                else None
            )
            or fetched_info.get("trailingPE")
            or (catalog_entry["pe_ratio"] if catalog_entry else sec_pe)
        )
        fwd_pe = (
            (
                cached_entry.get("forward_pe")
                if cached_entry and cached_entry.get("forward_pe")
                else None
            )
            or fetched_info.get("forwardPE")
            or (catalog_entry["forward_pe"] if catalog_entry else float(pe) * 0.9)
        )
        pb = (
            (
                cached_entry.get("pb_ratio")
                if cached_entry and cached_entry.get("pb_ratio")
                else None
            )
            or fetched_info.get("priceToBook")
            or (catalog_entry["pb_ratio"] if catalog_entry else 3.5)
        )
        ev_ebitda = (
            (
                cached_entry.get("ev_ebitda")
                if cached_entry and cached_entry.get("ev_ebitda")
                else None
            )
            or fetched_info.get("enterpriseToEbitda")
            or (catalog_entry["ev_ebitda"] if catalog_entry else 14.0)
        )
        div_y = (
            (cached_entry.get("dividend_yield") if cached_entry else None)
            or (
                fetched_info.get("dividendYield", 0.0) * 100.0
                if fetched_info.get("dividendYield") is not None
                else None
            )
            or (catalog_entry["dividend_yield"] if catalog_entry else 1.2)
        )

        pe_f = float(pe)
        if pe_f > sec_pe * 1.25:
            val_verdict = "Premium / Growth Multiple"
        elif pe_f < sec_pe * 0.80:
            val_verdict = "Attractive Valuation Discount"
        else:
            val_verdict = "Fair Value / Sector Aligned"

        valuation = ValuationMultiples(
            pe_ratio=round(pe_f, 1),
            forward_pe=round(float(fwd_pe), 1),
            pb_ratio=round(float(pb), 1),
            ev_ebitda=round(float(ev_ebitda), 1),
            dividend_yield=round(float(div_y), 2),
            sector_pe_median=sec_pe,
            valuation_verdict=val_verdict,
        )

        # 5. Narrative Synthesis for Pillars
        p1_text = (
            f"{company_name} maintains a strong competitive moat in {sector}, delivering "
            f"{fundamentals.revenue_growth_yoy:+.1f}% YoY revenue growth alongside operating margins of "
            f"{fundamentals.operating_margin:.1f}%. Capital efficiency remains solid with an ROE of {fundamentals.roe:.1f}% "
            f"and ROCE of {fundamentals.roce:.1f}%. Balance sheet leverage is managed at {fundamentals.debt_to_equity:.2f}x D/E."
        )

        p2_text = (
            f"Trading at {valuation.pe_ratio:.1f}x trailing earnings and {valuation.forward_pe:.1f}x forward earnings "
            f"relative to the sector benchmark median of {valuation.sector_pe_median:.1f}x. EV/EBITDA multiple stands at "
            f"{valuation.ev_ebitda:.1f}x with a dividend yield of {valuation.dividend_yield:.2f}%. Current multiple implies a "
            f"{valuation.valuation_verdict.lower()} stance."
        )

        catalysts = (
            catalog_entry["catalysts"]
            if catalog_entry
            else [
                "Market share expansion and steady demand in core business lines.",
                "Operating leverage and margin expansion through digital productivity programs.",
                "Disciplined capital allocation and steady dividend distribution policy.",
            ]
        )

        risks = (
            catalog_entry["risks"]
            if catalog_entry
            else [
                "Macro slowdown and sector-wide demand softening.",
                "Input cost inflation and potential margin compression.",
                "Evolving SEBI and sectoral regulatory compliance mandates.",
            ]
        )

        pillars = ResearchNotePillars(
            pillar_1_fundamentals=p1_text,
            pillar_2_valuation=p2_text,
            pillar_3_catalysts=catalysts,
            pillar_4_risks=risks,
        )

        # Overall summary verdict
        if fundamentals.roe >= 16.0 and valuation.pe_ratio <= sec_pe * 1.15:
            summary = "POSITIVE OVERWEIGHT"
        elif fundamentals.roe >= 12.0:
            summary = "NEUTRAL CORE HOLD"
        else:
            summary = "UNDERWEIGHT CAUTION"

        now_str = datetime.now(UTC).strftime("%Y-%m-%d")

        return EquityResearchNote(
            symbol=symbol_upper,
            company_name=company_name,
            sector=sector,
            as_of_date=now_str,
            market_cap_inr_cr=round(float(mcap), 0),
            fundamentals=fundamentals,
            valuation=valuation,
            pillars=pillars,
            summary_verdict=summary,
            disclaimer=MANDATORY_RESEARCH_DISCLAIMER,
        )
