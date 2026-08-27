"""Argus Sentinel — Automated Institutional Equity Research Note Generator.

Restores the 4-pillar fundamental research pipeline:
1. Fundamental Profile & Business Quality (Margins, Growth, ROE/ROCE, Leverage)
2. Valuation Multiples & Historical Bands (P/E, EV/EBITDA, P/B vs medians)
3. Key Operational & Macro Catalysts (Growth vectors, Capex cycles, Tailwinds)
4. Primary Downside & Regulatory Risks (Cost inflation, SEBI/RBI policy, FX risk)
"""

from argus_sentinel.research.generator import (
    EquityResearchNote,
    EquityResearchNoteGenerator,
    FundamentalMetrics,
    ResearchNotePillars,
    ValuationMultiples,
)

__all__ = [
    "EquityResearchNote",
    "EquityResearchNoteGenerator",
    "FundamentalMetrics",
    "ResearchNotePillars",
    "ValuationMultiples",
]
