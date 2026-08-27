"""Argus Core — SQLAlchemy ORM models for the Argus database.

These models map to TimescaleDB hypertables and standard PostgreSQL tables.
The actual hypertable creation and TimescaleDB-specific DDL is handled via
Alembic migrations (see migrations/ directory).
"""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


# ---------------------------------------------------------------------------
# Market Data (TimescaleDB hypertable)
# ---------------------------------------------------------------------------


class MarketOHLCV(Base):
    """OHLCV market data — stored as a TimescaleDB hypertable partitioned by time."""

    __tablename__ = "market_ohlcv"

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    exchange: Mapped[str] = mapped_column(String(16), primary_key=True)
    open: Mapped[float | None] = mapped_column(Double)
    high: Mapped[float | None] = mapped_column(Double)
    low: Mapped[float | None] = mapped_column(Double)
    close: Mapped[float | None] = mapped_column(Double)
    volume: Mapped[int | None] = mapped_column(BigInteger)
    adj_close: Mapped[float | None] = mapped_column(Double)


# ---------------------------------------------------------------------------
# Computed Features (TimescaleDB hypertable)
# ---------------------------------------------------------------------------


class ComputedFeature(Base):
    """Pre-computed feature vectors — signatures, Hurst, fractional diff, etc."""

    __tablename__ = "computed_features"

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    feature_set: Mapped[str] = mapped_column(String(64), primary_key=True)
    feature_vector: Mapped[list[float]] = mapped_column(ARRAY(Double))
    meta: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSONB)


# ---------------------------------------------------------------------------
# Labels (TimescaleDB hypertable)
# ---------------------------------------------------------------------------


class Label(Base):
    """Triple-barrier and meta-labels for supervised learning."""

    __tablename__ = "labels"

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    barrier_type: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[int] = mapped_column(Integer, nullable=False)
    t1: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ret: Mapped[float | None] = mapped_column(Double)
    confidence: Mapped[float | None] = mapped_column(Double)


# ---------------------------------------------------------------------------
# Model Predictions (TimescaleDB hypertable)
# ---------------------------------------------------------------------------


class Prediction(Base):
    """RSMG-Net predictions with confidence intervals and regime labels."""

    __tablename__ = "predictions"

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    prob_up: Mapped[float | None] = mapped_column(Double)
    expected_move: Mapped[float | None] = mapped_column(Double)
    ci_lower: Mapped[float | None] = mapped_column(Double)
    ci_upper: Mapped[float | None] = mapped_column(Double)
    regime: Mapped[str | None] = mapped_column(String(32))
    meta_confidence: Mapped[float | None] = mapped_column(Double)


# ---------------------------------------------------------------------------
# Portfolio State (TimescaleDB hypertable)
# ---------------------------------------------------------------------------


class PortfolioState(Base):
    """Portfolio weights and position sizes, tracked over time per strategy."""

    __tablename__ = "portfolio_state"

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    strategy: Mapped[str] = mapped_column(String(64), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    weight: Mapped[float | None] = mapped_column(Double)
    position_size: Mapped[float | None] = mapped_column(Double)
    kelly_fraction: Mapped[float | None] = mapped_column(Double)


# ---------------------------------------------------------------------------
# Audit Ledger (standard table, hash-chained for immutability)
# ---------------------------------------------------------------------------


class AuditEntry(Base):
    """Hash-chained immutable audit trail.

    Each entry's curr_hash = SHA256(prev_hash || payload || time), creating
    a tamper-evident chain. The optional HMAC signature provides additional
    tamper detection.
    """

    __tablename__ = "audit_ledger"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=datetime.utcnow, nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(128))
    actor: Mapped[str] = mapped_column(String(128), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    prev_hash: Mapped[str] = mapped_column(Text, nullable=False)
    curr_hash: Mapped[str] = mapped_column(Text, nullable=False)
    signature: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        Index("idx_audit_time", "time"),
        Index("idx_audit_entity", "entity_type", "entity_id"),
    )


# ---------------------------------------------------------------------------
# Compliance Rules & Events
# ---------------------------------------------------------------------------


class ComplianceRule(Base):
    """SEBI compliance rules encoded from the Master Circular."""

    __tablename__ = "compliance_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rule_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    regulation_ref: Mapped[str] = mapped_column(Text, nullable=False)
    rule_type: Mapped[str] = mapped_column(String(32), nullable=False)
    parameters: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class ComplianceEvent(Base):
    """Tracked compliance deadlines and their resolution status."""

    __tablename__ = "compliance_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fund_id: Mapped[str] = mapped_column(String(64), nullable=False)
    rule_id: Mapped[int] = mapped_column(Integer, ForeignKey("compliance_rules.id"))
    due_date: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending")
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    audit_entry_id: Mapped[int | None] = mapped_column(BigInteger, ForeignKey("audit_ledger.id"))


# ---------------------------------------------------------------------------
# Tax Computations
# ---------------------------------------------------------------------------


class TaxComputation(Base):
    """Per-investor tax calculations under IT Act 2025 (Sec 224 pass-through, Sec 393 TDS)."""

    __tablename__ = "tax_computations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fund_id: Mapped[str] = mapped_column(String(64), nullable=False)
    fy: Mapped[str] = mapped_column(String(16), nullable=False)
    investor_id: Mapped[str] = mapped_column(String(64), nullable=False)
    income_type: Mapped[str] = mapped_column(String(32), nullable=False)
    gross_amount: Mapped[float | None] = mapped_column(Double)
    tds_rate: Mapped[float | None] = mapped_column(Double)
    tds_amount: Mapped[float | None] = mapped_column(Double)
    net_amount: Mapped[float | None] = mapped_column(Double)
    passthrough_ref: Mapped[str | None] = mapped_column(String(32))
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


# ---------------------------------------------------------------------------
# External Platform Submissions
# ---------------------------------------------------------------------------


class PlatformSubmission(Base):
    """Records of submissions to external platforms (WQ BRAIN, Numerai, etc.)."""

    __tablename__ = "platform_submissions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32), nullable=False)
    submission_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_hash: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[float | None] = mapped_column(Double)
    rank: Mapped[int | None] = mapped_column(Integer)
    meta: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSONB)
    status: Mapped[str] = mapped_column(String(32), default="submitted")
