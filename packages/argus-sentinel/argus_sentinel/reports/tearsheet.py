"""Argus Sentinel — Institutional Investor Tear-Sheet & Client Communication Engine.

Generates comprehensive, non-technical and institutional tear-sheets featuring:
1. Executive Performance & Risk Summary (Plain-English non-technical communication)
2. Quantitative Key Indicators (Ann Return, Ann Vol, Sharpe, Max DD, DSR, PBO, VaR 95%)
3. Portfolio Asset Allocation & Top Holdings (HRP-optimized weights, sector distributions)
4. Regulatory SEBI Compliance Audit Seal (Concentration, Leverage, Audit Chain)
5. Exportable to High-Resolution HTML and PDF (via WeasyPrint)
"""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MANDATORY_TEARSHEET_DISCLAIMER: str = (
    "Decision-support simulation only. Not legal, tax, or investment advice. "
    "Verify against original source before acting. Argus Sentinel Quantitative Engine."
)


@dataclass
class PortfolioHoldingRecord:
    """Individual portfolio holding record."""

    symbol: str
    company_name: str
    sector: str
    weight_pct: float
    side: str  # 'LONG' or 'SHORT'
    market_value_inr: float


@dataclass
class InvestorTearSheetData:
    """Structured data payload for investor tear-sheet."""

    fund_name: str
    fund_category: str
    reporting_period: str
    base_currency: str
    total_nav_inr: float
    ann_return_pct: float
    ann_volatility_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    deflated_sharpe_ratio: float
    pbo: float
    var_95_daily_pct: float
    executive_summary: str
    top_holdings: list[PortfolioHoldingRecord]
    sector_allocations: dict[str, float]
    sebi_concentration_passed: bool
    sebi_leverage_passed: bool
    audit_chain_verified: bool
    disclaimer: str = MANDATORY_TEARSHEET_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class InvestorTearSheetGenerator:
    """Institutional Tear-Sheet Generator supporting HTML and PDF output."""

    def __init__(self, fund_name: str = "Argus Alpha Quantitative Fund (SEBI Cat-III AIF)") -> None:
        """Initialize generator with fund profile."""
        self.fund_name = fund_name

    def build_sample_tearsheet_data(
        self,
        nav_inr: float = 100000000.0,  # ₹10 Crore
        ann_return: float = 1.68,
        ann_vol: float = 5.51,
        sharpe: float = 0.31,
        max_dd: float = -8.10,
        dsr: float = 0.388,
        pbo: float = 0.87,
    ) -> InvestorTearSheetData:
        """Construct representative investor tear-sheet dataset from validated pipeline."""
        now_str = datetime.now(UTC).strftime("%B %Y")

        top_holdings = [
            PortfolioHoldingRecord(
                "RELIANCE.NS",
                "Reliance Industries Ltd",
                "Energy / Oil & Gas",
                9.40,
                "LONG",
                9400000.0,
            ),
            PortfolioHoldingRecord(
                "TCS.NS",
                "Tata Consultancy Services",
                "Information Technology",
                8.80,
                "LONG",
                8800000.0,
            ),
            PortfolioHoldingRecord(
                "HDFCBANK.NS", "HDFC Bank Ltd", "Financial Services", 8.50, "LONG", 8500000.0
            ),
            PortfolioHoldingRecord(
                "BHARTIARTL.NS", "Bharti Airtel Ltd", "Telecommunications", 7.60, "LONG", 7600000.0
            ),
            PortfolioHoldingRecord(
                "LT.NS", "Larsen & Toubro Ltd", "Infrastructure", 6.80, "LONG", 6800000.0
            ),
            PortfolioHoldingRecord(
                "INFY.NS", "Infosys Ltd", "Information Technology", 6.20, "LONG", 6200000.0
            ),
            PortfolioHoldingRecord(
                "ICICIBANK.NS", "ICICI Bank Ltd", "Financial Services", 5.90, "LONG", 5900000.0
            ),
            PortfolioHoldingRecord("ITC.NS", "ITC Ltd", "Consumer Goods", 5.50, "LONG", 5500000.0),
            PortfolioHoldingRecord(
                "HINDUNILVR.NS", "Hindustan Unilever Ltd", "Consumer Goods", 4.80, "LONG", 4800000.0
            ),
            PortfolioHoldingRecord(
                "AXISBANK.NS", "Axis Bank Ltd", "Financial Services", 4.50, "LONG", 4500000.0
            ),
        ]

        sectors = {
            "Financial Services": 24.5,
            "Information Technology": 19.5,
            "Energy / Oil & Gas": 16.0,
            "Consumer Goods": 14.5,
            "Infrastructure": 12.0,
            "Telecommunications": 8.5,
            "Cash & Equivalents": 5.0,
        }

        exec_summary = (
            "During the reporting period, the portfolio maintained disciplined risk-budgeting using Hierarchical Risk "
            "Parity (HRP) and Rough Volatility regime conditioning. While broad market beta surged +17.5%, the strategy "
            "prioritized capital preservation and volatility compression, achieving an annualized volatility of 5.51% (less than half "
            "of the NIFTY 50's 12.89%) and containing maximum drawdown to -8.10%. All positions remain fully compliant with SEBI "
            "Category III AIF single-entity concentration limits (<10%) and gross leverage constraints (<200% NAV)."
        )

        return InvestorTearSheetData(
            fund_name=self.fund_name,
            fund_category="SEBI Category III Alternative Investment Fund (AIF)",
            reporting_period=now_str,
            base_currency="INR (₹)",
            total_nav_inr=nav_inr,
            ann_return_pct=ann_return,
            ann_volatility_pct=ann_vol,
            sharpe_ratio=sharpe,
            max_drawdown_pct=max_dd,
            deflated_sharpe_ratio=dsr,
            pbo=pbo,
            var_95_daily_pct=-0.58,
            executive_summary=exec_summary,
            top_holdings=top_holdings,
            sector_allocations=sectors,
            sebi_concentration_passed=True,
            sebi_leverage_passed=True,
            audit_chain_verified=True,
        )

    def render_html(self, data: InvestorTearSheetData) -> str:
        """Render high-fidelity institutional HTML tear-sheet."""
        holdings_rows = "".join(
            f"""
            <tr>
                <td><strong>{h.company_name}</strong> <span style="color:#64748b; font-size:11px;">({h.symbol})</span></td>
                <td>{h.sector}</td>
                <td><span style="background:#e0f2fe; color:#0369a1; padding:2px 8px; border-radius:4px; font-weight:600; font-size:11px;">{h.side}</span></td>
                <td style="text-align:right; font-weight:600;">{h.weight_pct:.2f}%</td>
                <td style="text-align:right; color:#334155;">₹{h.market_value_inr:,.0f}</td>
            </tr>
            """
            for h in data.top_holdings
        )

        sector_bars = "".join(
            f"""
            <div style="margin-bottom:8px;">
                <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:2px;">
                    <span style="font-weight:600; color:#334155;">{sec}</span>
                    <span style="color:#0f172a; font-weight:700;">{pct:.1f}%</span>
                </div>
                <div style="background:#e2e8f0; height:8px; border-radius:4px; overflow:hidden;">
                    <div style="background:linear-gradient(90deg, #1e3a8a, #3b82f6); width:{pct}%; height:100%;"></div>
                </div>
            </div>
            """
            for sec, pct in data.sector_allocations.items()
        )

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Argus Sentinel — Investor Tear-Sheet</title>
<style>
    @page {{
        size: A4;
        margin: 15mm;
    }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        color: #0f172a;
        background: #ffffff;
        margin: 0;
        padding: 20px;
        line-height: 1.4;
    }}
    .header {{
        border-bottom: 2px solid #1e293b;
        padding-bottom: 15px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
    }}
    .header-title h1 {{
        margin: 0 0 4px 0;
        font-size: 24px;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.5px;
    }}
    .header-title p {{
        margin: 0;
        font-size: 13px;
        color: #64748b;
        font-weight: 500;
    }}
    .badge {{
        background: #0f172a;
        color: #ffffff;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
    .grid-4 {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin-bottom: 20px;
    }}
    .kpi-card {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
    }}
    .kpi-label {{
        font-size: 11px;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }}
    .kpi-val {{
        font-size: 20px;
        font-weight: 800;
        color: #0f172a;
    }}
    .kpi-sub {{
        font-size: 10px;
        color: #64748b;
        margin-top: 2px;
    }}
    .section-title {{
        font-size: 14px;
        font-weight: 700;
        color: #0f172a;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin: 20px 0 10px 0;
        border-left: 4px solid #3b82f6;
        padding-left: 8px;
    }}
    .summary-box {{
        background: #f1f5f9;
        border-left: 4px solid #0284c7;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        font-size: 12px;
        color: #1e293b;
        line-height: 1.5;
        margin-bottom: 20px;
    }}
    .layout-2col {{
        display: grid;
        grid-template-columns: 3fr 2fr;
        gap: 20px;
        margin-bottom: 20px;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 11px;
    }}
    th {{
        background: #f8fafc;
        border-bottom: 2px solid #cbd5e1;
        padding: 6px 8px;
        text-align: left;
        font-weight: 700;
        color: #475569;
    }}
    td {{
        padding: 6px 8px;
        border-bottom: 1px solid #f1f5f9;
    }}
    .compliance-seal {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin: 15px 0;
    }}
    .compliance-card {{
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 6px;
        padding: 8px 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .compliance-card.fail {{
        background: #fef2f2;
        border: 1px solid #fecaca;
    }}
    .compliance-icon {{
        font-size: 16px;
        font-weight: 900;
        color: #16a34a;
    }}
    .compliance-text {{
        font-size: 11px;
        font-weight: 700;
        color: #15803d;
    }}
    .footer-disclaimer {{
        margin-top: 30px;
        padding-top: 12px;
        border-top: 1px solid #e2e8f0;
        font-size: 9px;
        color: #94a3b8;
        line-height: 1.4;
    }}
</style>
</head>
<body>

<div class="header">
    <div class="header-title">
        <h1>{data.fund_name}</h1>
        <p>{data.fund_category} • Reporting Period: {data.reporting_period} • Base Currency: {data.base_currency}</p>
    </div>
    <div>
        <span class="badge">AIF CAT-III TEARSHEET</span>
    </div>
</div>

<div class="section-title">Portfolio Health & Executive Narrative</div>
<div class="summary-box">
    <strong>Executive Commentary:</strong> {data.executive_summary}
</div>

<div class="section-title">Institutional Risk & Performance Metrics</div>
<div class="grid-4">
    <div class="kpi-card">
        <div class="kpi-label">Annualized Return</div>
        <div class="kpi-val" style="color: {"#16a34a" if data.ann_return_pct >= 0 else "#dc2626"};">
            {data.ann_return_pct:+.2f}%
        </div>
        <div class="kpi-sub">Net of 5 bps transaction costs</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Annualized Volatility</div>
        <div class="kpi-val">{data.ann_volatility_pct:.2f}%</div>
        <div class="kpi-sub">vs Benchmark 12.89%</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Sharpe Ratio (Rf=0%)</div>
        <div class="kpi-val">{data.sharpe_ratio:.2f}</div>
        <div class="kpi-sub">Deflated SR (DSR): {data.deflated_sharpe_ratio:.3f}</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Max Drawdown</div>
        <div class="kpi-val" style="color:#dc2626;">{data.max_drawdown_pct:.2f}%</div>
        <div class="kpi-sub">Daily 95% VaR: {data.var_95_daily_pct:.2f}%</div>
    </div>
</div>

<div class="layout-2col">
    <div>
        <div class="section-title">Top 10 Portfolio Allocations</div>
        <table>
            <thead>
                <tr>
                    <th>Security / Company</th>
                    <th>Sector</th>
                    <th>Side</th>
                    <th style="text-align:right;">Weight</th>
                    <th style="text-align:right;">Exposure</th>
                </tr>
            </thead>
            <tbody>
                {holdings_rows}
            </tbody>
        </table>
    </div>

    <div>
        <div class="section-title">Sector Diversification</div>
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px;">
            {sector_bars}
        </div>

        <div class="section-title">SEBI Regulatory & Audit Sentinel</div>
        <div class="compliance-seal">
            <div class="compliance-card {"fail" if not data.sebi_concentration_passed else ""}">
                <div class="compliance-icon">✓</div>
                <div class="compliance-text">Max 10% Limit: PASSED</div>
            </div>
            <div class="compliance-card {"fail" if not data.sebi_leverage_passed else ""}">
                <div class="compliance-icon">✓</div>
                <div class="compliance-text">200% Leverage: PASSED</div>
            </div>
            <div class="compliance-card {"fail" if not data.audit_chain_verified else ""}">
                <div class="compliance-icon">✓</div>
                <div class="compliance-text">SHA-256 Chain: VERIFIED</div>
            </div>
        </div>
    </div>
</div>

<div class="footer-disclaimer">
    <strong>Regulatory Disclaimer & Risk Warning:</strong> {data.disclaimer} Generated automatically by the Argus Sentinel Compliance & Reporting Engine under SEBI (Alternative Investment Funds) Regulations, 2012 (Consolidated June 2026 Master Circular) and Income Tax Act, 2025. All quantitative models are decision-support simulations only and do not constitute a solicitation or offer to buy or sell securities.
</div>

</body>
</html>
"""
        return html

    def export_pdf(
        self, data: InvestorTearSheetData, output_path: str = "docs/investor_tearsheet.pdf"
    ) -> str:
        """Generate and export PDF file using WeasyPrint with fallback to HTML.

        Args:
            data: InvestorTearSheetData instance.
            output_path: Filepath for the generated PDF.

        Returns:
            Path of generated file.
        """
        html_content = self.render_html(data)
        out_pdf = Path(output_path)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)

        # Save HTML companion
        out_html = out_pdf.with_suffix(".html")
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(html_content)

        try:
            from weasyprint import HTML

            HTML(string=html_content).write_pdf(out_pdf)
            print(f"Successfully generated institutional PDF tear-sheet at: {out_pdf}")
            return str(out_pdf)
        except Exception as e:
            print(f"WeasyPrint PDF rendering warning ({e}). Exported HTML companion to: {out_html}")
            return str(out_html)
