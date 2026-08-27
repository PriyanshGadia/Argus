"""Initial schema creation including TimescaleDB hypertables and Argus tables

Revision ID: 001_initial_schema
Revises:
Create Date: 2026-08-27 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Ensure TimescaleDB extension is available if running on TimescaleDB
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")

    # 2. Market OHLCV
    op.create_table(
        "market_ohlcv",
        sa.Column("time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("exchange", sa.String(length=16), nullable=False),
        sa.Column("open", sa.Double(), nullable=True),
        sa.Column("high", sa.Double(), nullable=True),
        sa.Column("low", sa.Double(), nullable=True),
        sa.Column("close", sa.Double(), nullable=True),
        sa.Column("volume", sa.BigInteger(), nullable=True),
        sa.Column("adj_close", sa.Double(), nullable=True),
        sa.PrimaryKeyConstraint("time", "symbol", "exchange"),
    )
    # Enable hypertable if TimescaleDB is loaded
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
                PERFORM create_hypertable('market_ohlcv', 'time', if_not_exists => TRUE);
            END IF;
        END $$;
        """
    )

    # 3. Computed Features
    op.create_table(
        "computed_features",
        sa.Column("time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("feature_set", sa.String(length=64), nullable=False),
        sa.Column("feature_vector", postgresql.ARRAY(sa.Double()), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.PrimaryKeyConstraint("time", "symbol", "feature_set"),
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
                PERFORM create_hypertable('computed_features', 'time', if_not_exists => TRUE);
            END IF;
        END $$;
        """
    )

    # 4. Labels
    op.create_table(
        "labels",
        sa.Column("time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("barrier_type", sa.String(length=32), nullable=False),
        sa.Column("label", sa.Integer(), nullable=False),
        sa.Column("t1", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ret", sa.Double(), nullable=True),
        sa.Column("confidence", sa.Double(), nullable=True),
        sa.PrimaryKeyConstraint("time", "symbol", "barrier_type"),
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
                PERFORM create_hypertable('labels', 'time', if_not_exists => TRUE);
            END IF;
        END $$;
        """
    )

    # 5. Predictions
    op.create_table(
        "predictions",
        sa.Column("time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("prob_up", sa.Double(), nullable=True),
        sa.Column("expected_move", sa.Double(), nullable=True),
        sa.Column("ci_lower", sa.Double(), nullable=True),
        sa.Column("ci_upper", sa.Double(), nullable=True),
        sa.Column("regime", sa.String(length=32), nullable=True),
        sa.Column("meta_confidence", sa.Double(), nullable=True),
        sa.PrimaryKeyConstraint("time", "symbol", "model_version"),
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
                PERFORM create_hypertable('predictions', 'time', if_not_exists => TRUE);
            END IF;
        END $$;
        """
    )

    # 6. Portfolio State
    op.create_table(
        "portfolio_state",
        sa.Column("time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("strategy", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("weight", sa.Double(), nullable=True),
        sa.Column("position_size", sa.Double(), nullable=True),
        sa.Column("kelly_fraction", sa.Double(), nullable=True),
        sa.PrimaryKeyConstraint("time", "strategy", "symbol"),
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
                PERFORM create_hypertable('portfolio_state', 'time', if_not_exists => TRUE);
            END IF;
        END $$;
        """
    )

    # 7. Audit Ledger
    op.create_table(
        "audit_ledger",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("entity_type", sa.String(length=64), nullable=False),
        sa.Column("entity_id", sa.String(length=128), nullable=True),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("prev_hash", sa.Text(), nullable=False),
        sa.Column("curr_hash", sa.Text(), nullable=False),
        sa.Column("signature", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_audit_entity", "audit_ledger", ["entity_type", "entity_id"], unique=False)
    op.create_index("idx_audit_time", "audit_ledger", ["time"], unique=False)

    # 8. Compliance Rules
    op.create_table(
        "compliance_rules",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("rule_code", sa.String(length=64), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("regulation_ref", sa.Text(), nullable=False),
        sa.Column("rule_type", sa.String(length=32), nullable=False),
        sa.Column("parameters", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("rule_code"),
    )

    # 9. Compliance Events
    op.create_table(
        "compliance_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("fund_id", sa.String(length=64), nullable=False),
        sa.Column("rule_id", sa.Integer(), nullable=False),
        sa.Column("due_date", sa.DateTime(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("evidence", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("audit_entry_id", sa.BigInteger(), nullable=True),
        sa.ForeignKeyConstraint(["audit_entry_id"], ["audit_ledger.id"]),
        sa.ForeignKeyConstraint(["rule_id"], ["compliance_rules.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    # 10. Tax Computations
    op.create_table(
        "tax_computations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("fund_id", sa.String(length=64), nullable=False),
        sa.Column("fy", sa.String(length=16), nullable=False),
        sa.Column("investor_id", sa.String(length=64), nullable=False),
        sa.Column("income_type", sa.String(length=32), nullable=False),
        sa.Column("gross_amount", sa.Double(), nullable=True),
        sa.Column("tds_rate", sa.Double(), nullable=True),
        sa.Column("tds_amount", sa.Double(), nullable=True),
        sa.Column("net_amount", sa.Double(), nullable=True),
        sa.Column("passthrough_ref", sa.String(length=32), nullable=True),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    # 11. Platform Submissions
    op.create_table(
        "platform_submissions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("platform", sa.String(length=32), nullable=False),
        sa.Column("submission_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("payload_hash", sa.Text(), nullable=False),
        sa.Column("score", sa.Double(), nullable=True),
        sa.Column("rank", sa.Integer(), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="submitted"),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("platform_submissions")
    op.drop_table("tax_computations")
    op.drop_table("compliance_events")
    op.drop_table("compliance_rules")
    op.drop_index("idx_audit_time", table_name="audit_ledger")
    op.drop_index("idx_audit_entity", table_name="audit_ledger")
    op.drop_table("audit_ledger")
    op.drop_table("portfolio_state")
    op.drop_table("predictions")
    op.drop_table("labels")
    op.drop_table("computed_features")
    op.drop_table("market_ohlcv")
