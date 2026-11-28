"""Read the expected selected model while retaining immutable Stage 2 provenance."""
import json

import yaml

from mp299.config import ROOT


def selected_metadata(root=ROOT):
    original = json.loads((root / "reports/training_results.json").read_text())
    findings = yaml.safe_load((root / "reports/findings.yaml").read_text())
    version = int(findings["tracking"]["champion_version"])
    if version not in {1, 2}:
        raise ValueError("MP299 expects a v1 or v2 champion")
    result = {"version": version, "registered_model_name": original["registered_model_name"],
              "v1_run_id": original["best"]["run_id"]}
    if version == 1:
        result.update(run_id=original["best"]["run_id"], sha256=original["model_sha256"])
    else:
        report = json.loads((root / "reports/retraining_results.json").read_text())
        if (report["champion_version"] != 2 or report["decision"] != "promote"
                or report["v1_run_id"] != result["v1_run_id"]
                or report["model_v1_sha256"] != original["model_sha256"]
                or report["model_sha256"] != report["model_v2_sha256"]):
            raise ValueError("Selected v2 metadata disagrees with preserved v1 provenance")
        result.update(run_id=report["v2_run_id"], sha256=report["model_v2_sha256"])
    return result
