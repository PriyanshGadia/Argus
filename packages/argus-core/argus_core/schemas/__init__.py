"""Argus Core — Pydantic schemas for API request/response models."""

from datetime import datetime

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Market Data
# ---------------------------------------------------------------------------


class OHLCVRecord(BaseModel):
    """A single OHLCV record."""

    time: datetime
    symbol: str
    exchange: str
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: int | None = None
    adj_close: float | None = None


class OHLCVResponse(BaseModel):
    """Response containing multiple OHLCV records."""

    data: list[OHLCVRecord]
    count: int


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


class PredictionRecord(BaseModel):
    """A single RSMG-Net prediction."""

    time: datetime
    symbol: str
    model_version: str
    prob_up: float | None = None
    expected_move: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    regime: str | None = None
    meta_confidence: float | None = None


# ---------------------------------------------------------------------------
# Validation Metrics
# ---------------------------------------------------------------------------


class ValidationMetrics(BaseModel):
    """Validation metrics reported after every model evaluation."""

    deflated_sharpe: float = Field(description="Deflated Sharpe Ratio (DSR)")
    pbo: float = Field(description="Probability of Backtest Overfitting")
    cpcv_sharpe_mean: float = Field(description="Mean Sharpe across CPCV folds")
    cpcv_positive_frac: float = Field(description="Fraction of CPCV folds with positive Sharpe")
    raw_sharpe: float = Field(description="Raw (unadjusted) Sharpe ratio")
    annualized_return: float
    max_drawdown: float
    calmar_ratio: float


# ---------------------------------------------------------------------------
# Compliance
# ---------------------------------------------------------------------------


class ComplianceRuleResponse(BaseModel):
    """A compliance rule from the SEBI Master Circular."""

    id: int
    rule_code: str
    description: str
    regulation_ref: str
    rule_type: str
    is_active: bool


class ComplianceEventResponse(BaseModel):
    """A tracked compliance event/deadline."""

    id: int
    fund_id: str
    rule_code: str
    due_date: datetime
    status: str
    completed_at: datetime | None = None


# ---------------------------------------------------------------------------
# Platform Submissions
# ---------------------------------------------------------------------------


class SubmissionRecord(BaseModel):
    """A record of a submission to an external platform."""

    platform: str
    submission_time: datetime
    model_version: str
    score: float | None = None
    rank: int | None = None
    status: str


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """API health check response."""

    status: str
    version: str
    db_connected: bool = False
    redis_connected: bool = False
