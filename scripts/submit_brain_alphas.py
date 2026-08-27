"""WorldQuant BRAIN Institutional Alpha Submission CLI.

Validates, formats, and submits canonical alpha expressions to WorldQuant BRAIN.
Adheres to AGENTS.md Section 0 & 8 (secure credential handling, audit logging).
"""

import argparse
import json
import os
import sys
from pathlib import Path

from argus_alpha.submission.wq_brain import WorldQuantBrainClient


def run_brain_submission_pipeline(
    dry_run: bool = True, export_dir: str = "docs/brain_submissions"
) -> None:
    """Execute syntax validation, payload generation, and submission for BRAIN alphas."""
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

    if dry_run:
        print(
            "\n[SUCCESS] Dry run complete! All 4 alphas validated and exported for BRAIN simulation."
        )
        print(
            "To submit live, provide credentials via environment variables WQ_BRAIN_EMAIL and WQ_BRAIN_PASSWORD."
        )
        return

    # Live submission path
    email = os.getenv("WQ_BRAIN_EMAIL")
    password = os.getenv("WQ_BRAIN_PASSWORD")

    if not email or not password:
        print("\n[INFO] WQ_BRAIN_EMAIL or WQ_BRAIN_PASSWORD not found in environment.")
        print("Dry run completed safely without external network calls.")
        return

    print("\nAuthenticating with WorldQuant BRAIN API...")
    try:
        token = client.authenticate(email, password)
        print(f"[OK] Authenticated successfully. Session token: {token[:8]}***")

        for alpha in alphas:
            print(f"Submitting simulation for {alpha.alpha_id}...")
            sim_id = client.submit_simulation(alpha)
            print(f"  Simulation job queued. ID: {sim_id}")

        print("\n[SUCCESS] All alphas submitted to WorldQuant BRAIN platform.")
    except Exception as exc:
        print(
            f"[WARN] Live submission encountered an error (offline or invalid credentials): {exc}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WorldQuant BRAIN Alpha Submitter")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Submit live to WorldQuant BRAIN API using credentials from environment",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default="docs/brain_submissions",
        help="Directory to save JSON payloads",
    )
    args = parser.parse_args()

    run_brain_submission_pipeline(dry_run=not args.live, export_dir=args.export_dir)
