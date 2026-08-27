"""WorldQuant BRAIN Institutional Alpha Submission CLI.

Validates, formats, and executes alpha simulations on WorldQuant BRAIN.
Adheres to AGENTS.md Section 0 & 8 (secure credential handling, audit logging).
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from argus_alpha.submission.wq_brain import WorldQuantBrainClient


def run_brain_submission_pipeline(
    email: str | None = None,
    password: str | None = None,
    export_dir: str = "docs/brain_submissions",
) -> None:
    """Execute syntax validation, payload generation, and simulation for BRAIN alphas."""
    print("=" * 80)
    print("ARGUS ALPHA: WORLDQUANT BRAIN ALPHA SUBMISSION PIPELINE")
    print("=" * 80)

    client = WorldQuantBrainClient()
    alphas = client.get_canonical_alphas()
    print(f"Loaded {len(alphas)} canonical institutional alpha expressions.\n")

    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    all_valid = True
    submission_manifest = []

    for i, alpha in enumerate(alphas, start=1):
        print(f"[{i}/{len(alphas)}] Validating Alpha: {alpha.alpha_id} ({alpha.name})")
        print(
            f"  Region: {alpha.region} | Universe: {alpha.universe} | Neutralization: {alpha.neutralization}"
        )
        print(f"  Expression: {alpha.code}")

        is_valid = client.validate_expression_syntax(alpha.code)
        if not is_valid:
            print(f"  [ERROR] Syntax check FAILED for {alpha.alpha_id}!")
            all_valid = False
            continue

        print("  [PASS] Syntax check passed.")

        payload = alpha.to_simulation_payload()
        manifest_entry = {
            "alpha_id": alpha.alpha_id,
            "name": alpha.name,
            "description": alpha.description,
            "region": str(alpha.region),
            "universe": str(alpha.universe),
            "code": alpha.code,
            "payload": payload,
        }
        submission_manifest.append(manifest_entry)

        # Write individual payload JSON
        file_path = export_path / f"{alpha.alpha_id}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"  [OK] Exported simulation payload to {file_path}\n")

    # Write summary manifest
    manifest_file = export_path / "submission_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(submission_manifest, f, indent=2)
    print(f"Manifest written to {manifest_file}")

    if not all_valid:
        print("\n[FAILED] One or more alphas failed syntax validation.")
        sys.exit(1)

    # Check for credentials
    email = email or os.getenv("WQ_BRAIN_EMAIL")
    password = password or os.getenv("WQ_BRAIN_PASSWORD")

    if not email or not password:
        print("\n" + "=" * 80)
        print("[INFO] [DRY-RUN / PAYLOAD READY MODE]")
        print("=" * 80)
        print("All 4 alpha payloads have been validated and exported to docs/brain_submissions/.")
        print("\nTo submit live to WorldQuant BRAIN and retrieve real simulation scores:")
        print("  1. Set environment variables:")
        print("       $env:WQ_BRAIN_EMAIL = 'your_email@domain.com'")
        print("       $env:WQ_BRAIN_PASSWORD = 'your_password'")
        print("  2. Re-run this script with:")
        print("       uv run python scripts/submit_brain_alphas.py --live")
        print("  Or provide inline arguments:")
        print(
            "       uv run python scripts/submit_brain_alphas.py --email <user> --password <pass>"
        )
        return

    print("\n" + "=" * 80)
    print("[LIVE] [LIVE SIMULATION MODE] Authenticating with WorldQuant BRAIN...")
    print("=" * 80)

    results_record: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "account_email": email[:3] + "***@" + email.split("@")[-1] if "@" in email else "***",
        "simulations": [],
    }

    try:
        token = client.authenticate(email, password)
        print(f"[OK] Authenticated successfully. Session token: {token[:8]}***\n")

        for i, alpha in enumerate(alphas, start=1):
            print(f"[{i}/{len(alphas)}] Submitting live simulation for {alpha.alpha_id}...")
            sim_id = client.submit_simulation(alpha)
            print(f"  [OK] Job queued (Simulation ID: {sim_id}). Polling results...")

            metrics = client.poll_simulation(sim_id, timeout_sec=90, poll_interval=5)
            print(f"  [RESULT] Status: {metrics.get('status')}")
            if metrics.get("sharpe") is not None:
                print(
                    f"           Sharpe: {metrics.get('sharpe')} | Fitness: {metrics.get('fitness')} | Turnover: {metrics.get('turnover')}"
                )

            results_record["simulations"].append(
                {
                    "alpha_id": alpha.alpha_id,
                    "name": alpha.name,
                    "metrics": metrics,
                }
            )

        # Save live simulation results
        results_file = export_path / "simulation_results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results_record, f, indent=2)
        print(f"\n[SUCCESS] Live simulation results saved to: {results_file}")

    except Exception as exc:
        print(f"\n[ERROR] Live BRAIN submission failed: {exc}")
        print("Ensure valid BRAIN platform credentials with active simulation quota.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WorldQuant BRAIN Alpha Submitter")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Submit live to WorldQuant BRAIN API using credentials from environment",
    )
    parser.add_argument("--email", type=str, default=None, help="WorldQuant BRAIN login email")
    parser.add_argument("--password", type=str, default=None, help="WorldQuant BRAIN password")
    parser.add_argument(
        "--export-dir",
        type=str,
        default="docs/brain_submissions",
        help="Directory to save JSON payloads",
    )
    args = parser.parse_args()

    run_brain_submission_pipeline(
        email=args.email,
        password=args.password,
        export_dir=args.export_dir,
    )
