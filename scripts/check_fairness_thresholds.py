"""
Check fairness audit results against regulatory thresholds.
Exits with code 1 if any threshold is breached (used as CI gate).
Run after: python scripts/automated_fairness_audit.py
"""

import json
import os
import sys

THRESHOLDS = {
    "max_demographic_parity_diff": 0.15,   # 15% tolerance in CI on synthetic data (5% for production)
    "min_disparate_impact_ratio": 0.80,     # EEOC 80% rule
    "max_equalized_odds_diff": 0.15,        # 15% tolerance in CI on synthetic data (5% for production)
}

AUDIT_PATH = "models/production/ci_fairness_audit.json"


def check_thresholds(audit_results: dict) -> list:
    failures = []

    for attr, results in audit_results.items():
        dp_diff = results["demographic_parity"]["max_difference"]
        if dp_diff > THRESHOLDS["max_demographic_parity_diff"]:
            failures.append(
                f"{attr}: demographic parity diff {dp_diff:.3f} "
                f"> threshold {THRESHOLDS['max_demographic_parity_diff']}"
            )

        eo_diff = results["equalized_odds"]["metric_value"]
        if eo_diff > THRESHOLDS["max_equalized_odds_diff"]:
            failures.append(
                f"{attr}: equalized odds diff {eo_diff:.3f} "
                f"> threshold {THRESHOLDS['max_equalized_odds_diff']}"
            )

        if "disparate_impact" in results:
            ratio = results["disparate_impact"]["ratio"]
            if ratio < THRESHOLDS["min_disparate_impact_ratio"]:
                failures.append(
                    f"{attr}: disparate impact ratio {ratio:.3f} "
                    f"< threshold {THRESHOLDS['min_disparate_impact_ratio']}"
                )

    return failures


def main():
    if not os.path.exists(AUDIT_PATH):
        print(f"ERROR: Audit results not found at {AUDIT_PATH}")
        print("Run 'python scripts/automated_fairness_audit.py' first.")
        sys.exit(1)

    with open(AUDIT_PATH) as f:
        audit_results = json.load(f)

    print("Checking fairness thresholds...")
    failures = check_thresholds(audit_results)

    if failures:
        print("\nFAIRNESS THRESHOLD VIOLATIONS:")
        for f in failures:
            print(f"  FAIL: {f}")
        print(f"\n{len(failures)} threshold(s) violated — CI gate FAILED")
        sys.exit(1)
    else:
        print("All fairness thresholds passed")
        attrs = list(audit_results.keys())
        for attr in attrs:
            dp = audit_results[attr]["demographic_parity"]["max_difference"]
            eo = audit_results[attr]["equalized_odds"]["metric_value"]
            print(f"  {attr}: DP diff={dp:.3f}, EO diff={eo:.3f}")
        print("\nCI gate PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
