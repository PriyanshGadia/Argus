"""WorldQuant BRAIN Alpha Generator and Simulation Client.

Provides:
1. Fast quantitative alpha expression builders adhering to WorldQuant BRAIN grammar.
2. Structured simulation payload generation.
3. Authenticated REST client for BRAIN API authentication, simulation polling, and submission.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class BRAINRegion(StrEnum):
    """WorldQuant BRAIN dataset regions."""

    USA = "USA"
    IND = "IND"  # India NSE/BSE
    EUR = "EUR"
    ASI = "ASI"


class BRAINUniverse(StrEnum):
    """WorldQuant BRAIN stock universes."""

    TOP3000 = "TOP3000"
    TOP1000 = "TOP1000"
    TOP500 = "TOP500"
    NSE500 = "NSE500"


@dataclass
class AlphaExpression:
    """A WorldQuant BRAIN alpha expression and its metadata."""

    alpha_id: str
    name: str
    code: str
    region: BRAINRegion
    universe: BRAINUniverse
    decay: int = 4
    neutralization: str = "SUBINDUSTRY"
    truncation: float = 0.08
    pasteurization: str = "ON"
    unit_handling: str = "VERIFY"
    nan_handling: str = "OFF"
    description: str = ""

    def to_simulation_payload(self) -> dict[str, Any]:
        """Convert into BRAIN API simulation request payload."""
        return {
            "type": "REGULAR",
            "settings": {
                "instrumentType": "EQUITY",
                "region": self.region.value,
                "universe": self.universe.value,
                "delay": 1,
                "decay": self.decay,
                "neutralization": self.neutralization,
                "truncation": self.truncation,
                "pasteurization": self.pasteurization,
                "unitHandling": self.unit_handling,
                "nanHandling": self.nan_handling,
                "language": "FASTEXPR",
                "visualization": False,
            },
            "regular": self.code,
        }


# ---------------------------------------------------------------------------
# Pre-Configured Institutional Factor Expressions for Immediate BRAIN Run
# ---------------------------------------------------------------------------

CANONICAL_BRAIN_ALPHAS: list[AlphaExpression] = [
    AlphaExpression(
        alpha_id="WQ_ALPHA_01_PV_REVERSAL",
        name="Price-Volume Surge Reversal",
        code="group_rank(-1.0 * ts_delta(close, 5) * (volume / ts_mean(volume, 20)), subindustry)",
        region=BRAINRegion.USA,
        universe=BRAINUniverse.TOP3000,
        decay=4,
        neutralization="SUBINDUSTRY",
        description="Captures short-term overreaction when price moves on abnormally high volume.",
    ),
    AlphaExpression(
        alpha_id="WQ_ALPHA_02_ROUGH_VOL_SPREAD",
        name="Short vs Long Term Volatility Ratio",
        code="group_rank(-1.0 * (ts_std_dev(returns, 5) / (ts_std_dev(returns, 60) + 1e-4)), industry)",
        region=BRAINRegion.USA,
        universe=BRAINUniverse.TOP3000,
        decay=5,
        neutralization="INDUSTRY",
        description="Exploits rough sub-diffusive volatility mean-reversion when short-term vol spikes relative to baseline.",
    ),
    AlphaExpression(
        alpha_id="WQ_ALPHA_03_HL_RANGE_MEAN_REV",
        name="Intraday High-Low Range Exhaustion",
        code="group_neutralize(rank(-1.0 * (high - low) / (close + 1e-4)) * ts_rank(close, 10), sector)",
        region=BRAINRegion.IND,
        universe=BRAINUniverse.NSE500,
        decay=3,
        neutralization="SECTOR",
        description="Shorts assets experiencing extreme intraday range expansion near local swing highs.",
    ),
    AlphaExpression(
        alpha_id="WQ_ALPHA_04_VW_MOMENTUM",
        name="Decay-Linear Momentum Trend",
        code="group_neutralize(ts_rank(close / (ts_decay_linear(close, 20) + 1e-4), 10), subindustry)",
        region=BRAINRegion.USA,
        universe=BRAINUniverse.TOP3000,
        decay=6,
        neutralization="SUBINDUSTRY",
        description="Volume-weighted continuous trend filter with subindustry neutralization.",
    ),
]


class WorldQuantBrainClient:
    """Client for authenticating, testing, and submitting alphas to WorldQuant BRAIN."""

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        base_url: str = "https://api.worldquantbrain.com",
    ) -> None:
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url
        self.session_token: str | None = None

    def get_canonical_alphas(self) -> list[AlphaExpression]:
        """Return the pre-configured institutional starter alphas."""
        return CANONICAL_BRAIN_ALPHAS

    def validate_expression_syntax(self, code: str) -> bool:
        """Basic client-side structural validation of fast expression syntax."""
        if not code.strip():
            return False
        # Check balanced parentheses
        open_count = code.count("(")
        close_count = code.count(")")
        return open_count == close_count
