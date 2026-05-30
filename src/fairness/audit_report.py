import os
import json
from datetime import date
from typing import Dict
import pandas as pd


class FairnessAuditReport:
    """
    Generate a structured fairness audit report from comprehensive_audit() output.
    Exports both a human-readable text summary and a machine-readable CSV.
    """

    PASS_THRESHOLDS = {
        "max_demographic_parity_diff": 0.05,
        "min_disparate_impact_ratio": 0.80,
        "max_equalized_odds_diff": 0.05,
    }

    def __init__(self, audit_results: Dict, model_version: str = "v1.0"):
        self.audit_results = audit_results
        self.model_version = model_version
        self.audit_date = date.today().isoformat()

    def _check_pass(self, attribute: str, results: Dict) -> Dict[str, bool]:
        checks = {}
        dp = results["demographic_parity"]
        checks["demographic_parity"] = (
            dp["max_difference"] <= self.PASS_THRESHOLDS["max_demographic_parity_diff"]
        )
        eo = results["equalized_odds"]
        checks["equalized_odds"] = (
            eo["metric_value"] <= self.PASS_THRESHOLDS["max_equalized_odds_diff"]
        )
        if "disparate_impact" in results:
            checks["disparate_impact"] = results["disparate_impact"]["passes_80_percent_rule"]
        return checks

    def overall_pass(self) -> bool:
        for attr, results in self.audit_results.items():
            checks = self._check_pass(attr, results)
            if not all(checks.values()):
                return False
        return True

    def to_text(self) -> str:
        lines = [
            "=" * 70,
            f"FAIRNESS AUDIT REPORT  |  Model: {self.model_version}  |  Date: {self.audit_date}",
            "=" * 70,
        ]
        for attr, results in self.audit_results.items():
            lines.append(f"\n--- {attr.upper()} ---")
            dp = results["demographic_parity"]
            lines.append("  Demographic Parity (approval rates):")
            for group, rate in dp["approval_rates"].items():
                lines.append(f"    {group}: {rate:.2%}")
            status = "PASS" if dp["max_difference"] <= 0.05 else "FAIL"
            lines.append(f"    Max difference: {dp['max_difference']:.2%}  [{status}]")

            eo = results["equalized_odds"]
            status = "PASS" if eo["metric_value"] <= 0.05 else "FAIL"
            lines.append(f"  Equalized Odds max diff: {eo['metric_value']:.4f}  [{status}]")

            if "disparate_impact" in results:
                di = results["disparate_impact"]
                status = "PASS" if di["passes_80_percent_rule"] else "FAIL"
                lines.append(
                    f"  Disparate Impact ratio: {di['ratio']:.3f}  [{status}]"
                    f"  ({di['protected_group']} vs {di['reference_group']})"
                )

        lines.append("\n" + "=" * 70)
        overall = "PASSED" if self.overall_pass() else "FAILED"
        lines.append(f"OVERALL FAIRNESS STATUS: {overall}")
        lines.append("=" * 70)
        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for attr, results in self.audit_results.items():
            dp = results["demographic_parity"]
            eo = results["equalized_odds"]
            di = results.get("disparate_impact", {})
            rows.append({
                "model_version": self.model_version,
                "audit_date": self.audit_date,
                "attribute": attr,
                "demographic_parity_diff": round(dp["max_difference"], 4),
                "equalized_odds_diff": round(eo["metric_value"], 4),
                "disparate_impact_ratio": round(di.get("ratio", float("nan")), 4),
                "passes_80_rule": di.get("passes_80_percent_rule", None),
                "overall_pass": all(self._check_pass(attr, results).values()),
            })
        return pd.DataFrame(rows)

    def save(self, output_dir: str = "models/production"):
        os.makedirs(output_dir, exist_ok=True)
        text_path = os.path.join(output_dir, f"fairness_audit_{self.audit_date}.txt")
        csv_path = os.path.join(output_dir, f"fairness_audit_{self.audit_date}.csv")
        json_path = os.path.join(output_dir, f"fairness_audit_{self.audit_date}.json")

        with open(text_path, "w") as f:
            f.write(self.to_text())

        self.to_dataframe().to_csv(csv_path, index=False)

        with open(json_path, "w") as f:
            json.dump(self.audit_results, f, indent=2, default=str)

        print(f"Audit report saved: {text_path}, {csv_path}, {json_path}")
        return text_path, csv_path, json_path
