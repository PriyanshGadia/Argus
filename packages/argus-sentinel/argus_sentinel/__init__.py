"""Argus Sentinel — AIF compliance, tax calculation, audit ledger, and RAG copilot."""

from argus_sentinel.audit.ledger import (
    AuditLedgerEngine,
    AuditVerificationResult,
    compute_entry_hash,
    compute_hmac_signature,
)
from argus_sentinel.compliance.rule_engine import (
    SEBI_RULES,
    AIFCategory,
    AIFComplianceEngine,
    ComplianceEvaluation,
    ComplianceSeverity,
    RegulatoryRule,
)
from argus_sentinel.rag.copilot import (
    CopilotAnswer,
    RegulatoryDocumentChunk,
    RegulatoryKnowledgeIndex,
    SentinelRAGCopilot,
)
from argus_sentinel.tax.passthrough import (
    TAX_RULES,
    AIFTaxEngine,
    FundIncomeStream,
    IncomeType,
    InvestorDistribution,
    InvestorType,
)

__version__ = "0.1.0"

__all__ = [
    "SEBI_RULES",
    "TAX_RULES",
    "AIFCategory",
    "AIFComplianceEngine",
    "AIFTaxEngine",
    "AuditLedgerEngine",
    "AuditVerificationResult",
    "ComplianceEvaluation",
    "ComplianceSeverity",
    "CopilotAnswer",
    "FundIncomeStream",
    "IncomeType",
    "InvestorDistribution",
    "InvestorType",
    "RegulatoryDocumentChunk",
    "RegulatoryKnowledgeIndex",
    "RegulatoryRule",
    "SentinelRAGCopilot",
    "compute_entry_hash",
    "compute_hmac_signature",
]
