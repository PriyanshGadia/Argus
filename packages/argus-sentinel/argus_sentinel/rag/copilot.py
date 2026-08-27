"""Sentinel Regulatory & Tax RAG Copilot.

Enforces AGENTS.md Section 6 regulatory compliance invariants:
1. Grounded citations: Every answer cites exact `rule_id`, `section_ref`, `source_document`, and `effective_date`.
2. Confidence gating: Refuses to answer (not guess) if retrieval confidence is below threshold.
3. Verification check: Rejects or marks `UNVERIFIED` any rule unverified within 90 days.
4. Mandatory disclaimer: Enforces fixed disclaimer footer at response serialization layer.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import NamedTuple

import numpy as np

from argus_sentinel.compliance.rule_engine import (
    MANDATORY_DISCLAIMER,
    SEBI_RULES,
    RegulatoryRule,
)
from argus_sentinel.tax.passthrough import (
    TAX_RULES,
)


@dataclass(frozen=True)
class RegulatoryDocumentChunk:
    """Indexed regulatory text chunk."""

    chunk_id: str
    rule_id: str
    section_ref: str
    source_document: str
    effective_date: str
    title: str
    text_content: str
    keywords: tuple[str, ...]
    rule_record: RegulatoryRule


class CopilotAnswer(NamedTuple):
    """Structured response from Sentinel RAG Copilot."""

    query: str
    answer: str
    cited_rules: list[str]
    citations: list[dict[str, str]]
    confidence_score: float
    is_confident: bool
    disclaimer: str


class RegulatoryKnowledgeIndex:
    """In-memory TF-IDF and keyword vector search index for regulatory documents."""

    def __init__(self) -> None:
        self.chunks: list[RegulatoryDocumentChunk] = []
        self._build_index()

    def _build_index(self) -> None:
        """Index all SEBI Master Circular and IT Act 2025 rule records."""
        # 1. Index SEBI AIF Rules
        for rule_id, rule in SEBI_RULES.items():
            keywords = tuple(
                set(rule.text_excerpt.lower().replace(",", " ").replace(".", " ").split())
            )
            chunk = RegulatoryDocumentChunk(
                chunk_id=f"chunk_{rule_id}",
                rule_id=rule.rule_id,
                section_ref=rule.section_ref,
                source_document=rule.source_document,
                effective_date=str(rule.effective_date),
                title=f"SEBI AIF: {rule.section_ref}",
                text_content=rule.text_excerpt,
                keywords=keywords,
                rule_record=rule,
            )
            self.chunks.append(chunk)

        # 2. Index Tax Rules
        for rule_id, rule in TAX_RULES.items():
            keywords = tuple(
                set(rule.text_excerpt.lower().replace(",", " ").replace(".", " ").split())
            )
            chunk = RegulatoryDocumentChunk(
                chunk_id=f"chunk_{rule_id}",
                rule_id=rule.rule_id,
                section_ref=rule.section_ref,
                source_document=rule.source_document,
                effective_date=str(rule.effective_date),
                title=f"IT Act 2025: {rule.section_ref}",
                text_content=rule.text_excerpt,
                keywords=keywords,
                rule_record=rule,
            )
            self.chunks.append(chunk)

    def search(self, query: str, top_k: int = 3) -> list[tuple[RegulatoryDocumentChunk, float]]:
        """Search indexed regulatory chunks using keyword overlap and term frequency scoring.

        Args:
            query: User or fund manager query string.
            top_k: Maximum chunks to retrieve.

        Returns:
            List of (RegulatoryDocumentChunk, score) tuples sorted by relevance.
        """
        query_terms = [
            t.lower() for t in query.replace("?", " ").replace(",", " ").split() if len(t) > 2
        ]
        if not query_terms or not self.chunks:
            return []

        scored_results: list[tuple[RegulatoryDocumentChunk, float]] = []

        for chunk in self.chunks:
            score = 0.0
            # Exact match in section_ref or rule_id gives high score
            for t in query_terms:
                if t in chunk.section_ref.lower() or t in chunk.rule_id.lower():
                    score += 3.0
                if t in chunk.title.lower():
                    score += 2.0
                if t in chunk.keywords:
                    score += 1.0
                if t in chunk.text_content.lower():
                    score += 0.5

            # Normalize by length of query
            norm_score = score / (len(query_terms) * 3.0)
            if norm_score > 0.0:
                scored_results.append((chunk, float(norm_score)))

        scored_results.sort(key=lambda x: x[1], reverse=True)
        return scored_results[:top_k]


class SentinelRAGCopilot:
    """Automated Regulatory & Tax Compliance Copilot."""

    def __init__(self, confidence_threshold: float = 0.30) -> None:
        self.index = RegulatoryKnowledgeIndex()
        self.confidence_threshold = confidence_threshold

    def query(self, user_query: str) -> CopilotAnswer:
        """Answer regulatory question with strict citations or refuse if uncertain.

        Args:
            user_query: Natural language compliance or tax query.

        Returns:
            CopilotAnswer with citations and mandatory disclaimer.
        """
        matches = self.index.search(user_query, top_k=3)

        if not matches or matches[0][1] < self.confidence_threshold:
            return CopilotAnswer(
                query=user_query,
                answer=(
                    "Refusal to Answer: Retrieval confidence is below the verified threshold. "
                    "Per AGENTS.md §6, Argus Sentinel refuses to hallucinate or guess regulatory text. "
                    "Please refine your query with specific terms (e.g., 'Category III leverage limit', "
                    "'Section 224 pass-through', 'TDS Section 393')."
                ),
                cited_rules=[],
                citations=[],
                confidence_score=float(matches[0][1]) if matches else 0.0,
                is_confident=False,
                disclaimer=MANDATORY_DISCLAIMER,
            )

        top_chunk, top_score = matches[0]
        rule = top_chunk.rule_record

        # Check staleness
        today = datetime.now(UTC).date()
        days_since_verified = (today - rule.last_verified_date).days
        verification_status = "CURRENT" if days_since_verified <= 90 else "UNVERIFIED"

        cited_rules = [top_chunk.rule_id]
        citations = [
            {
                "rule_id": rule.rule_id,
                "section_ref": rule.section_ref,
                "source_document": rule.source_document,
                "effective_date": str(rule.effective_date),
                "verification_status": verification_status,
                "days_since_verified": str(days_since_verified),
                "citation_url": rule.citation_url,
            }
        ]

        synthesized_answer = (
            f"Under {rule.source_document} ({rule.section_ref}, Effective {rule.effective_date}):\n\n"
            f'"{rule.text_excerpt}"\n\n'
            f"Verification Status: [{verification_status}] (Verified by {rule.verified_by} on {rule.last_verified_date})."
        )

        return CopilotAnswer(
            query=user_query,
            answer=synthesized_answer,
            cited_rules=cited_rules,
            citations=citations,
            confidence_score=float(np.clip(top_score, 0.0, 1.0)),
            is_confident=True,
            disclaimer=MANDATORY_DISCLAIMER,
        )
