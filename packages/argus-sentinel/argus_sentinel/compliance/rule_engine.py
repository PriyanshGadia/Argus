"""SEBI Compliance Rule Engine & Calendar for Alternative Investment Funds (AIFs).

Based on:
- SEBI (Alternative Investment Funds) Regulations, 2012 (as amended).
- SEBI Master Circular for Alternative Investment Funds (consolidated June 2026).

Enforces AGENTS.md Section 6 regulatory compliance invariants:
1. Versioned immutable RegulatoryRule records.
2. 90-day verification staleness monitoring.
3. Mandatory institutional disclaimer footer serialization on every rule evaluation.
4. Hard Category II and Category III AIF investment and leverage restrictions.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, NamedTuple

MANDATORY_DISCLAIMER = (
    "Decision-support simulation only. Not legal, tax, or investment advice. "
    "Verify against original source before acting."
)


class AIFCategory(StrEnum):
    """SEBI AIF Category classifications."""

    CAT_1 = "Category I"
    CAT_2 = "Category II"
    CAT_3 = "Category III"


class ComplianceSeverity(StrEnum):
    """Severity of compliance breach."""

    INFO = "INFO"
    WARNING = "WARNING"
    BREACH = "BREACH"


@dataclass(frozen=True)
class RegulatoryRule:
    """Versioned regulatory rule record matching AGENTS.md Section 6 specification."""

    rule_id: str
    section_ref: str
    source_document: str
    effective_date: date
    superseded_by: str | None
    superseded_date: date | None
    text_excerpt: str
    citation_url: str
    last_verified_date: date
    verified_by: str

    def is_stale(self, max_days: int = 90) -> bool:
        """Check if rule has not been verified within the required rolling window."""
        today = datetime.now(UTC).date()
        return (today - self.last_verified_date).days > max_days


class ComplianceEvaluation(NamedTuple):
    """Result of a portfolio compliance rule check."""

    rule_id: str
    rule_name: str
    passed: bool
    severity: ComplianceSeverity
    observed_value: Decimal
    threshold_value: Decimal
    details: str
    disclaimer: str
    evaluated_at: datetime


# ---------------------------------------------------------------------------
# Canonical SEBI Regulatory Rules Registry (Versioned & Verified)
# ---------------------------------------------------------------------------

SEBI_RULES: dict[str, RegulatoryRule] = {
    "SEBI_AIF_CAT3_CONCENTRATION": RegulatoryRule(
        rule_id="SEBI_AIF_CAT3_CONCENTRATION",
        section_ref="Reg 15(1)(d)",
        source_document="SEBI Master Circular for AIFs (June 2026)",
        effective_date=date(2026, 6, 1),
        superseded_by=None,
        superseded_date=None,
        text_excerpt=(
            "Category III AIFs shall not invest more than 10% of the investable funds in an Investee Company "
            "directly or through investment in units of other AIFs."
        ),
        citation_url="https://www.sebi.gov.in/legal/master-circulars/jun-2026/master-circular-for-aifs.html",
        last_verified_date=date(2026, 8, 15),
        verified_by="Argus Compliance Review Team",
    ),
    "SEBI_AIF_CAT3_LEVERAGE": RegulatoryRule(
        rule_id="SEBI_AIF_CAT3_LEVERAGE",
        section_ref="Reg 15(1)(c) read with Circular SEBI/HO/IMD/DF6/CIR/P/2020/24",
        source_document="SEBI Master Circular for AIFs (June 2026)",
        effective_date=date(2026, 6, 1),
        superseded_by=None,
        superseded_date=None,
        text_excerpt=(
            "The maximum permissible leverage for Category III AIFs shall not exceed 2 times (200%) "
            "of the Net Asset Value (NAV) of the fund/scheme on a gross exposure basis."
        ),
        citation_url="https://www.sebi.gov.in/legal/master-circulars/jun-2026/master-circular-for-aifs.html",
        last_verified_date=date(2026, 8, 15),
        verified_by="Argus Compliance Review Team",
    ),
    "SEBI_AIF_CAT2_CONCENTRATION": RegulatoryRule(
        rule_id="SEBI_AIF_CAT2_CONCENTRATION",
        section_ref="Reg 15(1)(c)",
        source_document="SEBI Master Circular for AIFs (June 2026)",
        effective_date=date(2026, 6, 1),
        superseded_by=None,
        superseded_date=None,
        text_excerpt=(
            "Category I and II AIFs shall not invest more than 25% of the investable funds in an Investee Company."
        ),
        citation_url="https://www.sebi.gov.in/legal/master-circulars/jun-2026/master-circular-for-aifs.html",
        last_verified_date=date(2026, 8, 15),
        verified_by="Argus Compliance Review Team",
    ),
}


class AIFComplianceEngine:
    """Automated pre-trade and post-trade compliance validation engine for AIFs."""

    def __init__(self, category: AIFCategory = AIFCategory.CAT_3) -> None:
        self.category = category
        self.rules = SEBI_RULES

    def check_concentration_limit(
        self,
        investee_exposure: Decimal,
        investable_funds: Decimal,
        investee_name: str = "Target Company",
    ) -> ComplianceEvaluation:
        """Verify investment concentration against regulatory thresholds.

        Args:
            investee_exposure: Aggregate currency investment in single investee.
            investable_funds: Total investable corpus of the fund/scheme.
            investee_name: Name or identifier of target entity.

        Returns:
            ComplianceEvaluation record with passed status and mandatory disclaimer.
        """
        now = datetime.now(UTC)
        if investable_funds <= Decimal("0"):
            return ComplianceEvaluation(
                rule_id="SEBI_AIF_CONCENTRATION",
                rule_name="Single Investee Concentration Limit",
                passed=False,
                severity=ComplianceSeverity.BREACH,
                observed_value=Decimal("100.0"),
                threshold_value=Decimal("10.0"),
                details="Investable corpus must be strictly positive.",
                disclaimer=MANDATORY_DISCLAIMER,
                evaluated_at=now,
            )

        pct_exposure = (investee_exposure / investable_funds) * Decimal("100.0")

        if self.category == AIFCategory.CAT_3:
            rule = self.rules["SEBI_AIF_CAT3_CONCENTRATION"]
            threshold = Decimal("10.0")  # 10% for Cat III
        else:
            rule = self.rules["SEBI_AIF_CAT2_CONCENTRATION"]
            threshold = Decimal("25.0")  # 25% for Cat I/II

        passed = pct_exposure <= threshold
        severity = (
            ComplianceSeverity.INFO
            if passed
            else (
                ComplianceSeverity.WARNING
                if pct_exposure <= threshold * Decimal("1.05")
                else ComplianceSeverity.BREACH
            )
        )

        details = (
            f"Exposure to {investee_name} is {pct_exposure:.2f}% (Limit: {threshold:.2f}%). "
            f"{'Compliant with' if passed else 'Breached'} SEBI {rule.section_ref}."
        )

        return ComplianceEvaluation(
            rule_id=rule.rule_id,
            rule_name="Single Investee Concentration Limit",
            passed=passed,
            severity=severity,
            observed_value=pct_exposure,
            threshold_value=threshold,
            details=details,
            disclaimer=MANDATORY_DISCLAIMER,
            evaluated_at=now,
        )

    def check_leverage_limit(
        self,
        gross_derivative_exposure: Decimal,
        nav: Decimal,
    ) -> ComplianceEvaluation:
        """Verify Category III AIF leverage limit (max 200% / 2x NAV).

        Args:
            gross_derivative_exposure: Sum of long and short notional exposure.
            nav: Current Net Asset Value of the scheme.

        Returns:
            ComplianceEvaluation record.
        """
        now = datetime.now(UTC)
        rule = self.rules["SEBI_AIF_CAT3_LEVERAGE"]
        threshold_multiple = Decimal("2.0")  # 2x NAV

        if nav <= Decimal("0"):
            return ComplianceEvaluation(
                rule_id=rule.rule_id,
                rule_name="Cat III Gross Leverage Limit",
                passed=False,
                severity=ComplianceSeverity.BREACH,
                observed_value=Decimal("999.0"),
                threshold_value=threshold_multiple,
                details="NAV must be positive for leverage computation.",
                disclaimer=MANDATORY_DISCLAIMER,
                evaluated_at=now,
            )

        leverage_multiple = gross_derivative_exposure / nav
        passed = leverage_multiple <= threshold_multiple
        severity = ComplianceSeverity.INFO if passed else ComplianceSeverity.BREACH

        details = (
            f"Gross exposure leverage is {leverage_multiple:.2f}x NAV (Permissible: {threshold_multiple:.2f}x). "
            f"{'Within' if passed else 'Exceeds'} permissible limits under {rule.section_ref}."
        )

        return ComplianceEvaluation(
            rule_id=rule.rule_id,
            rule_name="Cat III Gross Leverage Limit",
            passed=passed,
            severity=severity,
            observed_value=leverage_multiple,
            threshold_value=threshold_multiple,
            details=details,
            disclaimer=MANDATORY_DISCLAIMER,
            evaluated_at=now,
        )

    def audit_all_rules_freshness(self) -> list[dict[str, Any]]:
        """Audit all registered rules against the 90-day verification requirement."""
        stale_rules = []
        for r_id, rule in self.rules.items():
            if rule.is_stale(max_days=90):
                stale_rules.append(
                    {
                        "rule_id": r_id,
                        "last_verified_date": rule.last_verified_date.isoformat(),
                        "status": "UNVERIFIED_STALE",
                    }
                )
        return stale_rules
