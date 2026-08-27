"""WorldQuant BRAIN Alpha Generator, Simulation & Live API Client.

Provides:
1. Fast quantitative alpha expression builders adhering to WorldQuant BRAIN grammar.
2. Structured simulation payload generation (FASTEXPR).
3. Authenticated REST client for WorldQuant BRAIN API authentication, simulation polling, and real metrics extraction.
"""

import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import requests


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
        code="group_rank(-1.0 * ts_delta(close, 5) * (volume / (ts_mean(volume, 20) + 1e-4)), subindustry)",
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
        base_url: str = "https://api.worldquantbrain.com",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json",
            }
        )
        self.is_authenticated = False

    def get_canonical_alphas(self) -> list[AlphaExpression]:
        """Return the pre-configured institutional starter alphas."""
        return CANONICAL_BRAIN_ALPHAS

    def validate_expression_syntax(self, code: str) -> bool:
        """Basic client-side structural validation of fast expression syntax."""
        if not code.strip():
            return False
        open_count = code.count("(")
        close_count = code.count(")")
        return open_count == close_count

    def authenticate(self, email: str, password: str) -> str:
        """Authenticate with WorldQuant BRAIN API using basic credentials."""
        auth_url = f"{self.base_url}/authentication"
        resp = self.session.post(auth_url, auth=(email, password), timeout=15)

        if resp.status_code in (200, 201):
            self.is_authenticated = True
            # Extract token if in JSON or cookies
            try:
                data = resp.json()
                token = (
                    data.get("token")
                    or data.get("session_id")
                    or resp.cookies.get("session")
                    or "AUTHENTICATED_COOKIE"
                )
            except Exception:
                token = resp.cookies.get("session") or "AUTHENTICATED_COOKIE"
            return token
        else:
            raise PermissionError(
                f"BRAIN authentication failed with HTTP {resp.status_code}: {resp.text}"
            )

    def submit_simulation(self, alpha: AlphaExpression) -> str:
        """Submit a simulation job to WorldQuant BRAIN API."""
        if not self.is_authenticated:
            raise PermissionError("Must call authenticate() before submitting simulations.")

        sim_url = f"{self.base_url}/simulations"
        payload = alpha.to_simulation_payload()
        resp = self.session.post(sim_url, json=payload, timeout=20)

        if resp.status_code in (200, 201, 202):
            location = resp.headers.get("Location") or ""
            try:
                data = resp.json()
                sim_id = data.get("id") or (location.split("/")[-1] if location else "JOB_QUEUED")
            except Exception:
                sim_id = location.split("/")[-1] if location else "JOB_QUEUED"
            return sim_id
        else:
            raise RuntimeError(f"Simulation submission failed ({resp.status_code}): {resp.text}")

    def poll_simulation(
        self, sim_id: str, timeout_sec: int = 120, poll_interval: int = 5
    ) -> dict[str, Any]:
        """Poll simulation status until completion and extract performance statistics."""
        if not self.is_authenticated:
            raise PermissionError("Must call authenticate() before polling simulations.")

        poll_url = f"{self.base_url}/simulations/{sim_id}"
        start_time = time.time()

        while time.time() - start_time < timeout_sec:
            resp = self.session.get(poll_url, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                status = data.get("status", "").upper()
                if status in ("COMPLETED", "DONE", "FINISHED"):
                    # Extract alpha metrics
                    alpha_record = data.get("alpha", {})
                    metrics = {
                        "sim_id": sim_id,
                        "status": "COMPLETED",
                        "sharpe": alpha_record.get("sharpe") or data.get("sharpe"),
                        "fitness": alpha_record.get("fitness") or data.get("fitness"),
                        "turnover": alpha_record.get("turnover") or data.get("turnover"),
                        "returns": alpha_record.get("returns") or data.get("returns"),
                        "drawdown": alpha_record.get("drawdown") or data.get("drawdown"),
                        "long_count": alpha_record.get("longCount"),
                        "short_count": alpha_record.get("shortCount"),
                        "raw_response": data,
                    }
                    return metrics
                elif status in ("FAILED", "ERROR"):
                    raise RuntimeError(
                        f"Simulation {sim_id} failed on platform: {data.get('message', 'Unknown error')}"
                    )

            time.sleep(poll_interval)

        return {
            "sim_id": sim_id,
            "status": "TIMEOUT",
            "message": f"Simulation did not finish within {timeout_sec}s",
        }
