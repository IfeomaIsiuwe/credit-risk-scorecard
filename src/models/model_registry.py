import json
import os
import joblib
from datetime import datetime
from typing import Dict, Any, Optional


REGISTRY_FILE = "models/production/registry.json"


class ModelRegistry:
    """
    Lightweight file-based model registry.
    Tracks versions, metadata, and performance metrics alongside serialised artefacts.
    """

    def __init__(self, registry_path: str = REGISTRY_FILE):
        self.registry_path = registry_path
        self._records: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if os.path.exists(self.registry_path):
            with open(self.registry_path) as f:
                return json.load(f)
        return {}

    def _save(self):
        os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
        with open(self.registry_path, "w") as f:
            json.dump(self._records, f, indent=2, default=str)

    def register(
        self,
        version: str,
        model,
        metrics: Dict[str, float],
        model_dir: str = "models/production",
        description: str = "",
    ) -> str:
        artefact_path = os.path.join(model_dir, f"scorecard_{version}.joblib")
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, artefact_path)

        self._records[version] = {
            "version": version,
            "registered_at": datetime.utcnow().isoformat(),
            "artefact_path": artefact_path,
            "metrics": metrics,
            "description": description,
        }
        self._save()
        print(f"Registered model version {version} at {artefact_path}")
        return artefact_path

    def load(self, version: str):
        if version not in self._records:
            raise KeyError(f"Model version '{version}' not found in registry")
        path = self._records[version]["artefact_path"]
        return joblib.load(path)

    def get_best(self, metric: str = "auc_roc"):
        """Return the version with the highest value for a given metric."""
        if not self._records:
            raise RuntimeError("Registry is empty")
        return max(
            self._records.values(),
            key=lambda r: r["metrics"].get(metric, 0),
        )

    def list_versions(self) -> Dict[str, Any]:
        return {v: r["metrics"] for v, r in self._records.items()}

    def promote_to_production(self, version: str, production_path: str = "models/production/scorecard_v1.joblib"):
        model = self.load(version)
        joblib.dump(model, production_path)
        self._records[version]["promoted_at"] = datetime.utcnow().isoformat()
        self._records[version]["production_path"] = production_path
        self._save()
        print(f"Version {version} promoted to {production_path}")
        return model
