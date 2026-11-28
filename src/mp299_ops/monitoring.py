"""Independently audit the team's PSI and save reproducible, aggregate evidence.

No model is fitted, no registry alias is changed and no raw CSV is written.
Prepared with AI assistance for Aryan's Ops contribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mp299.cleaning import clean
from mp299.config import ROOT, load_params
from mp299.drift import EPS, bin_edges, psi_table


def counted_psi(reference_counts: list[int], current_counts: list[int]) -> float:
    """Independent scalar calculation from bin counts, using the team's floor."""
    for counts in (reference_counts, current_counts):
        if (len(counts) != 10 or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) == 0):
            raise ValueError("Expected ten nonnegative counts with a nonzero total")
    ref_total, cur_total = sum(reference_counts), sum(current_counts)
    return sum((max(c / cur_total, EPS) - max(r / ref_total, EPS))
               * math.log(max(c / cur_total, EPS) / max(r / ref_total, EPS))
               for r, c in zip(reference_counts, current_counts))


def audit_distributions(reference, current, columns):
    calculated = psi_table(reference, current, columns)
    detail = {}
    for col in columns:
        edges = bin_edges(reference[col], bins=10)
        # Deliberately do not call np.histogram here: independently count every bin.
        counts = []
        for frame in (reference, current):
            values = frame[col].dropna().to_numpy(dtype=float)
            if not len(values) or not np.isfinite(values).all():
                raise ValueError(f"{col}: invalid observations")
            counts.append([int(((values >= a) & (values < b)).sum())
                           for a, b in zip(edges[:-1], edges[1:])])
            if sum(counts[-1]) != len(values):
                raise AssertionError(f"{col}: observations lost at bin boundaries")
        value = counted_psi(*counts)
        if round(value, 4) != calculated[col]:
            raise AssertionError(f"{col}: independent PSI disagrees with implementation")
        unique_quantiles = np.unique(np.quantile(reference[col].dropna(), np.linspace(0, 1, 11)))
        detail[col] = {
            "bins": 10, "method": "quantile" if len(unique_quantiles) == 11 else "width_fallback",
            "interior_edges": edges[1:-1].tolist(), "outer_edges": ["-inf", "+inf"],
            "reference_counts": counts[0], "current_counts": counts[1], "psi": value,
        }
    return {"psi": calculated, "most_drifted_feature": max(calculated, key=calculated.get),
            "features": detail}


def verify_saved_drift(evidence: dict, findings: dict, psi_report: dict, numeric: list[str]):
    """CSV-free consistency check suitable for every CI run; raises on stale output."""
    if set(evidence["features"]) != set(numeric) or set(evidence["psi"]) != set(numeric):
        raise ValueError("Drift evidence must cover exactly the numeric input features")
    recomputed = {}
    for col in numeric:
        entry = evidence["features"][col]
        if entry["bins"] != 10 or len(entry["interior_edges"]) != 9:
            raise ValueError(f"{col}: expected ten bins")
        edges = entry["interior_edges"]
        if not all(math.isfinite(x) for x in edges) or not all(a < b for a, b in zip(edges, edges[1:])):
            raise ValueError(f"{col}: invalid reference bin edges")
        counts = entry["reference_counts"], entry["current_counts"]
        if [sum(c) for c in counts] != [evidence["reference_rows"], evidence["current_rows"]]:
            raise ValueError(f"{col}: bin counts differ from dataset row counts")
        value = counted_psi(*counts)
        if not math.isclose(value, entry["psi"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{col}: PSI does not agree with recorded counts")
        recomputed[col] = round(value, 4)
    worst = max(recomputed, key=recomputed.get)
    for report in (evidence, psi_report, findings["monitoring"]):
        if report["psi"] != recomputed or report["most_drifted_feature"] != worst:
            raise ValueError("PSI evidence, psi.json and findings.yaml disagree")
    return recomputed


def audit_repository(root: Path = ROOT):
    params = load_params(root / "params.yaml")
    fingerprints = {}
    for name in ("train", "later"):
        path = root / params["data"][name]
        raw = path.read_bytes()
        pointer = yaml.safe_load(Path(str(path) + ".dvc").read_text())["outs"][0]
        if hashlib.md5(raw).hexdigest() != pointer["md5"] or len(raw) != pointer["size"]:
            raise ValueError(f"{name}: original data bytes differ from DVC pointer")
        fingerprints[name + "_sha256"] = hashlib.sha256(raw).hexdigest()
    if fingerprints["train_sha256"] != params["training"]["expected_data_sha256"]:
        raise ValueError("Training SHA256 does not match the team's original data")
    train, _ = clean(pd.read_csv(root / params["data"]["train"]), params)
    later = pd.read_csv(root / params["data"]["later"])
    result = audit_distributions(train, later, params["features"]["numeric"])
    result.update(status="passed", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  epsilon=EPS, empty_bin_policy="floor each fraction at epsilon; no renormalization",
                  reference_rows=len(train), current_rows=len(later), **fingerprints)
    verify_saved_drift(result, yaml.safe_load((root / "reports/findings.yaml").read_text()),
                       json.loads((root / "reports/psi.json").read_text()), params["features"]["numeric"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ops-stage4-drift.json")
    args = parser.parse_args()
    result = audit_repository()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "psi": result["psi"],
                      "most_drifted_feature": result["most_drifted_feature"]}, indent=2))


if __name__ == "__main__":
    main()
