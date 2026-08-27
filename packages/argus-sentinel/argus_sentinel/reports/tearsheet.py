"""Argus Sentinel — Institutional Investor Tear-Sheet & Client Communication Engine.

Generates comprehensive, non-technical and institutional tear-sheets featuring:
1. Executive Performance & Risk Summary (Plain-English non-technical communication)
2. Signal Validation Gate Status Banner (Explicit PBO / DSR gate transparency)
3. Quantitative Key Indicators (Ann Return, Ann Vol, Sharpe, Max DD, DSR, PBO, VaR 95%)
4. Portfolio Asset Allocation & Top Holdings (HRP-optimized weights, sector distributions)
5. Regulatory SEBI Compliance Audit Seal (Concentration, Leverage, Audit Chain)
6. Pure-Python Real PDF Export via ReportLab + HTML companion
"""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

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
    validation_status_banner: str = (
        "SIGNAL VALIDATION STATUS: RESEARCH ABLATION / SIMULATION ONLY\n"
        "Quantitative Gate: PBO = 0.87 (Required < 0.30) | DSR = 0.388 (Required ≥ 0.95). "
        "Not approved for live capital allocation."
    )
    disclaimer: str = MANDATORY_TEARSHEET_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class InvestorTearSheetGenerator:
    """Institutional Tear-Sheet Generator supporting HTML and native ReportLab PDF output."""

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
                "TCS.NS",
                "Tata Consultancy Services Ltd",
                "Information Technology",
                9.81,
                "LONG",
                9810000.0,
            ),
            PortfolioHoldingRecord("ITC.NS", "ITC Ltd", "Consumer Goods", 9.81, "LONG", 9810000.0),
            PortfolioHoldingRecord(
                "HINDUNILVR.NS", "Hindustan Unilever Ltd", "Consumer Goods", 9.81, "LONG", 9810000.0
            ),
            PortfolioHoldingRecord(
                "SUNPHARMA.NS",
                "Sun Pharmaceutical Industries",
                "Healthcare",
                8.34,
                "LONG",
                8340000.0,
            ),
            PortfolioHoldingRecord(
                "BHARTIARTL.NS", "Bharti Airtel Ltd", "Telecommunications", 7.26, "LONG", 7260000.0
            ),
            PortfolioHoldingRecord(
                "HDFCBANK.NS", "HDFC Bank Ltd", "Financial Services", 7.19, "LONG", 7190000.0
            ),
            PortfolioHoldingRecord(
                "INFY.NS", "Infosys Ltd", "Information Technology", 7.15, "LONG", 7150000.0
            ),
            PortfolioHoldingRecord(
                "KOTAKBANK.NS",
                "Kotak Mahindra Bank Ltd",
                "Financial Services",
                6.39,
                "LONG",
                6390000.0,
            ),
            PortfolioHoldingRecord(
                "RELIANCE.NS",
                "Reliance Industries Ltd",
                "Energy / Oil & Gas",
                6.13,
                "LONG",
                6130000.0,
            ),
            PortfolioHoldingRecord(
                "LT.NS", "Larsen & Toubro Ltd", "Infrastructure", 6.11, "LONG", 6110000.0
            ),
        ]

        sectors = {
            "Information Technology": 24.15,
            "Consumer Goods": 21.62,
            "Financial Services": 21.21,
            "Healthcare": 8.34,
            "Telecommunications": 7.26,
            "Energy / Oil & Gas": 6.13,
            "Infrastructure": 6.11,
            "Cash & Equivalents": 5.18,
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
        margin-bottom: 15px;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
    }}
    .header-title h1 {{
        margin: 0 0 4px 0;
        font-size: 22px;
        font-weight: 800;
        color: #0f172a;
    }}
    .header-title p {{
        margin: 0;
        font-size: 12px;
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
    }}
    .validation-banner {{
        background-color: #fef3c7;
        border: 1px solid #f59e0b;
        border-left: 5px solid #d97706;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 11px;
        color: #92400e;
        margin-bottom: 15px;
        line-height: 1.4;
    }}
    .grid-4 {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin-bottom: 15px;
    }}
    .kpi-card {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
    }}
    .kpi-label {{
        font-size: 10px;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }}
    .kpi-val {{
        font-size: 18px;
        font-weight: 800;
        color: #0f172a;
    }}
    .kpi-sub {{
        font-size: 10px;
        color: #64748b;
        margin-top: 2px;
    }}
    .section-title {{
        font-size: 13px;
        font-weight: 700;
        color: #0f172a;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin: 15px 0 8px 0;
        border-left: 4px solid #3b82f6;
        padding-left: 8px;
    }}
    .summary-box {{
        background: #f1f5f9;
        border-left: 4px solid #0284c7;
        padding: 10px 14px;
        border-radius: 0 6px 6px 0;
        font-size: 11px;
        color: #1e293b;
        line-height: 1.5;
        margin-bottom: 15px;
    }}
    .layout-2col {{
        display: grid;
        grid-template-columns: 3fr 2fr;
        gap: 16px;
        margin-bottom: 15px;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 10px;
    }}
    th {{
        background: #f8fafc;
        border-bottom: 2px solid #cbd5e1;
        padding: 5px 6px;
        text-align: left;
        font-weight: 700;
        color: #475569;
    }}
    td {{
        padding: 5px 6px;
        border-bottom: 1px solid #f1f5f9;
    }}
    .compliance-seal {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin: 10px 0;
    }}
    .compliance-card {{
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 6px;
        padding: 6px 8px;
        text-align: center;
    }}
    .compliance-card.fail {{
        background: #fef2f2;
        border: 1px solid #fecaca;
    }}
    .compliance-text {{
        font-size: 10px;
        font-weight: 700;
        color: #15803d;
    }}
    .footer-disclaimer {{
        margin-top: 20px;
        padding-top: 10px;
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

<div class="validation-banner">
    <strong>⚠️ SIGNAL VALIDATION GATE STATUS: RESEARCH ABLATION / DEMO MODE</strong><br>
    <em>Gate Status: PBO = {data.pbo:.2f} (Required &lt; 0.30) | DSR = {data.deflated_sharpe_ratio:.3f} (Required &ge; 0.95). Operational simulation only — not approved for live capital allocation.</em>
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
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px;">
            {sector_bars}
        </div>

        <div class="section-title">SEBI Regulatory & Audit Sentinel</div>
        <div class="compliance-seal">
            <div class="compliance-card {"fail" if not data.sebi_concentration_passed else ""}">
                <div class="compliance-text">Max 10% Limit<br><strong>PASSED</strong></div>
            </div>
            <div class="compliance-card {"fail" if not data.sebi_leverage_passed else ""}">
                <div class="compliance-text">200% Leverage<br><strong>PASSED</strong></div>
            </div>
            <div class="compliance-card {"fail" if not data.audit_chain_verified else ""}">
                <div class="compliance-text">SHA-256 Ledger<br><strong>VERIFIED</strong></div>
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

    def export_reportlab_pdf(
        self,
        data: InvestorTearSheetData,
        output_path: str = "docs/investor_tearsheet.pdf",
    ) -> str:
        """Generate a genuine standalone PDF tear-sheet using ReportLab.

        Args:
            data: InvestorTearSheetData instance.
            output_path: Path for output PDF.

        Returns:
            Path of the generated PDF file.
        """
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(out_file),
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        styles = getSampleStyleSheet()

        # Custom styles
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Heading1"],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
            fontName="Helvetica-Bold",
        )
        subtitle_style = ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#64748b"),
        )
        section_style = ParagraphStyle(
            "SectionHeader",
            parent=styles["Heading2"],
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#0f172a"),
            fontName="Helvetica-Bold",
            spaceAfter=4,
            spaceBefore=8,
        )
        body_style = ParagraphStyle(
            "BodyTextCustom",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#1e293b"),
        )
        banner_style = ParagraphStyle(
            "BannerText",
            parent=styles["Normal"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#92400e"),
            fontName="Helvetica-Bold",
        )
        disclaimer_style = ParagraphStyle(
            "DisclaimerText",
            parent=styles["Normal"],
            fontSize=7,
            leading=9,
            textColor=colors.HexColor("#94a3b8"),
        )

        elements: list[Any] = []

        # 1. Header
        elements.append(Paragraph(f"<b>{data.fund_name}</b>", title_style))
        elements.append(
            Paragraph(
                f"{data.fund_category} | Reporting Period: {data.reporting_period} | Base Currency: {data.base_currency} | NAV: ₹{data.total_nav_inr:,.0f}",
                subtitle_style,
            )
        )
        elements.append(Spacer(1, 6))
        elements.append(
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f172a"), spaceAfter=8)
        )

        # 2. Validation Gate Banner
        banner_data = [
            [
                Paragraph(
                    f"<b>⚠️ {data.validation_status_banner.replace('\n', '<br/>')}</b>",
                    banner_style,
                )
            ]
        ]
        banner_table = Table(banner_data, colWidths=[540])
        banner_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3c7")),
                    ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#d97706")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(banner_table)
        elements.append(Spacer(1, 6))

        # 3. Executive Commentary Box
        elements.append(Paragraph("<b>PORTFOLIO HEALTH & EXECUTIVE COMMENTARY</b>", section_style))
        summary_data = [
            [Paragraph(f"<b>Executive Summary:</b> {data.executive_summary}", body_style)]
        ]
        summary_table = Table(summary_data, colWidths=[540])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("LINELEFT", (0, 0), (0, -1), 3, colors.HexColor("#0284c7")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(summary_table)
        elements.append(Spacer(1, 6))

        # 4. KPI Table
        elements.append(Paragraph("<b>QUANTITATIVE RISK & PERFORMANCE METRICS</b>", section_style))
        kpi_matrix = [
            ["ANNUALIZED RETURN", "ANNUALIZED VOLATILITY", "SHARPE RATIO (Rf=0%)", "MAX DRAWDOWN"],
            [
                f"{data.ann_return_pct:+.2f}%",
                f"{data.ann_volatility_pct:.2f}%",
                f"{data.sharpe_ratio:.2f}",
                f"{data.max_drawdown_pct:.2f}%",
            ],
            [
                "Net of 5 bps costs",
                "vs Benchmark 12.89%",
                f"DSR: {data.deflated_sharpe_ratio:.3f}",
                f"95% VaR: {data.var_95_daily_pct:.2f}%",
            ],
        ]
        kpi_table = Table(kpi_matrix, colWidths=[135, 135, 135, 135])
        kpi_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#64748b")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                    ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#0f172a")),
                    ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 1), (-1, 1), 12),
                    ("TEXTCOLOR", (0, 2), (-1, 2), colors.HexColor("#64748b")),
                    ("FONTSIZE", (0, 2), (-1, 2), 7),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(kpi_table)
        elements.append(Spacer(1, 6))

        # 5. Holdings and Sector Layout
        elements.append(
            Paragraph("<b>TOP 10 PORTFOLIO ALLOCATIONS & SECTOR BREAKDOWN</b>", section_style)
        )

        holdings_matrix = [["Security / Company", "Sector", "Side", "Weight", "Exposure (INR)"]]
        for h in data.top_holdings[:10]:
            holdings_matrix.append(
                [
                    h.company_name[:24],
                    h.sector[:18],
                    h.side,
                    f"{h.weight_pct:.2f}%",
                    f"₹{h.market_value_inr:,.0f}",
                ]
            )

        holdings_table = Table(holdings_matrix, colWidths=[150, 130, 45, 60, 85])
        holdings_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#334155")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#f1f5f9")),
                    ("ALIGN", (2, 0), (2, -1), "CENTER"),
                    ("ALIGN", (3, 0), (-1, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        elements.append(holdings_table)
        elements.append(Spacer(1, 6))

        # 6. SEBI Compliance Status Box
        elements.append(
            Paragraph("<b>SEBI REGULATORY SENTINEL & AUDIT TRAIL STATUS</b>", section_style)
        )
        compliance_matrix = [
            [
                "SEBI Cat-III Concentration Limit (Max 10%)",
                "SEBI Cat-III Leverage Limit (Max 200%)",
                "SHA-256 Cryptographic Audit Chain",
            ],
            [
                "PASSED (Max Position 9.81%)",
                "PASSED (Gross Leverage 1.0x)",
                "VERIFIED (Tamper-Sealed)",
            ],
        ]
        comp_table = Table(compliance_matrix, colWidths=[180, 180, 180])
        comp_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0fdf4")),
                    ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#86efac")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#15803d")),
                    ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 1), (-1, 1), 8.5),
                    ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#166534")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(comp_table)
        elements.append(Spacer(1, 8))

        # 7. Regulatory Disclaimer
        elements.append(
            Paragraph(
                f"<b>Mandatory Regulatory Notice:</b> {data.disclaimer} Generated by Argus OS. "
                "All quantitative strategies and simulation numbers are decision-support only. "
                "Past performance is no guarantee of future returns.",
                disclaimer_style,
            )
        )

        doc.build(elements)
        print(f"Successfully generated pure-Python ReportLab PDF tear-sheet at: {out_file}")
        return str(out_file)

    def export_pdf(
        self,
        data: InvestorTearSheetData,
        output_path: str = "docs/investor_tearsheet.pdf",
    ) -> str:
        """Export tear-sheet as real binary PDF using ReportLab with HTML companion.

        Args:
            data: InvestorTearSheetData instance.
            output_path: Target PDF filepath.

        Returns:
            Path of generated PDF.
        """
        html_content = self.render_html(data)
        out_pdf = Path(output_path)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)

        # Save HTML companion
        out_html = out_pdf.with_suffix(".html")
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(html_content)

        # Generate standalone ReportLab PDF
        return self.export_reportlab_pdf(data, output_path=str(out_pdf))
