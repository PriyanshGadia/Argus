"""Hash-chained immutable audit ledger service for institutional compliance.

Creates a cryptographic tamper-evident record of all system events (trades, risk checks,
compliance validations, tax distributions, and NAV reconciliations).
"""

import hashlib
import hmac
import json
from datetime import UTC, datetime
from typing import Any, NamedTuple


class AuditVerificationResult(NamedTuple):
    """Result of audit ledger integrity verification."""

    is_valid: bool
    total_entries: int
    corrupted_entry_id: int | None
    error_message: str | None


def compute_entry_hash(
    prev_hash: str,
    timestamp: datetime,
    event_type: str,
    entity_type: str,
    actor: str,
    payload: dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 hash of an audit entry.

    Canonicalizes payload to formatted JSON to guarantee reproducible hashing.

    Args:
        prev_hash: SHA-256 hash of previous audit record ('GENESIS' for first record).
        timestamp: Event creation datetime.
        event_type: Category of event.
        entity_type: Type of entity involved.
        actor: System service or user initiating event.
        payload: Event payload dictionary.

    Returns:
        Hexadecimal SHA-256 hash string.
    """
    canonical_payload = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    iso_time = timestamp.astimezone(UTC).isoformat()

    content = f"{prev_hash}|{iso_time}|{event_type}|{entity_type}|{actor}|{canonical_payload}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_hmac_signature(entry_hash: str, secret_key: str) -> str:
    """Compute HMAC-SHA256 signature for extra tamper detection.

    Args:
        entry_hash: Computed entry hash.
        secret_key: Institutional master audit signing key.

    Returns:
        Hexadecimal HMAC signature.
    """
    return hmac.new(
        secret_key.encode("utf-8"),
        entry_hash.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class AuditLedgerEngine:
    """In-memory and persistent cryptographic audit ledger engine."""

    GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000"

    def __init__(self, hmac_secret_key: str | None = None) -> None:
        """Initialize audit engine.

        Args:
            hmac_secret_key: Optional HMAC key for tamper sealing.
        """
        self.secret_key = hmac_secret_key

    def create_entry(
        self,
        event_type: str,
        entity_type: str,
        actor: str,
        payload: dict[str, Any],
        prev_hash: str | None = None,
        entity_id: str | None = None,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Generate a validated, hash-chained audit record.

        Args:
            event_type: Event category.
            entity_type: Target entity.
            actor: Actor who initiated event.
            payload: Event data.
            prev_hash: Previous record hash (defaults to GENESIS if None).
            entity_id: Optional entity ID.
            timestamp: Event time (defaults to now).

        Returns:
            Dictionary representation of the immutable audit record.
        """
        ts = timestamp or datetime.now(UTC)
        p_hash = prev_hash or self.GENESIS_HASH

        c_hash = compute_entry_hash(
            prev_hash=p_hash,
            timestamp=ts,
            event_type=event_type,
            entity_type=entity_type,
            actor=actor,
            payload=payload,
        )

        sig = compute_hmac_signature(c_hash, self.secret_key) if self.secret_key else None

        return {
            "time": ts,
            "event_type": event_type,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "actor": actor,
            "payload": payload,
            "prev_hash": p_hash,
            "curr_hash": c_hash,
            "signature": sig,
        }

    def verify_chain(
        self,
        records: list[dict[str, Any]],
    ) -> AuditVerificationResult:
        """Verify the cryptographic integrity of an entire sequence of audit records.

        Checks that:
        1. Every curr_hash matches the SHA-256 of its contents.
        2. Every prev_hash equals the previous record's curr_hash.
        3. All HMAC signatures (if configured) are authentic.

        Args:
            records: Chronologically ordered list of audit entry dicts.

        Returns:
            AuditVerificationResult with validation status and error location if any.
        """
        if not records:
            return AuditVerificationResult(
                is_valid=True, total_entries=0, corrupted_entry_id=None, error_message=None
            )

        expected_prev_hash = self.GENESIS_HASH

        for idx, rec in enumerate(records):
            # Check link to previous
            if rec["prev_hash"] != expected_prev_hash:
                return AuditVerificationResult(
                    is_valid=False,
                    total_entries=len(records),
                    corrupted_entry_id=idx,
                    error_message=(
                        f"Hash chain broken at index {idx}: expected prev_hash "
                        f"{expected_prev_hash}, got {rec['prev_hash']}"
                    ),
                )

            # Recompute content hash
            expected_curr_hash = compute_entry_hash(
                prev_hash=rec["prev_hash"],
                timestamp=rec["time"],
                event_type=rec["event_type"],
                entity_type=rec["entity_type"],
                actor=rec["actor"],
                payload=rec["payload"],
            )

            if rec["curr_hash"] != expected_curr_hash:
                return AuditVerificationResult(
                    is_valid=False,
                    total_entries=len(records),
                    corrupted_entry_id=idx,
                    error_message=(
                        f"Payload tampering at index {idx}: computed hash "
                        f"{expected_curr_hash}, recorded hash {rec['curr_hash']}"
                    ),
                )

            # Check signature if present
            if self.secret_key and rec.get("signature"):
                expected_sig = compute_hmac_signature(rec["curr_hash"], self.secret_key)
                if rec["signature"] != expected_sig:
                    return AuditVerificationResult(
                        is_valid=False,
                        total_entries=len(records),
                        corrupted_entry_id=idx,
                        error_message=f"Invalid HMAC signature at index {idx}",
                    )

            expected_prev_hash = rec["curr_hash"]

        return AuditVerificationResult(
            is_valid=True,
            total_entries=len(records),
            corrupted_entry_id=None,
            error_message=None,
        )
