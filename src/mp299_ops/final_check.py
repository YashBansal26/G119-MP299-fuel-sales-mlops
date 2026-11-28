"""Read-only Stage 4 handoff checks; never train, register or promote a model.

Exit 2 means incomplete team work, exit 1 means inconsistent/broken evidence.
--allow-pending is a CI preflight, never a claim that final submission is ready.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from mp299.config import ROOT, load_params
from mp299_ops.monitoring import audit_repository, verify_saved_drift

ZONES = {"City", "Highway", "Industrial"}


def chronological_split(later: pd.DataFrame, date_col: str = "date"):
    """Stable date order; 70% update / 30% check, with no fitting here."""
    ordered = later.copy()
    dates = pd.to_datetime(ordered[date_col], errors="raise")
    if dates.isna().any():
        raise ValueError("later dates must not be missing")
    ordered = ordered.iloc[np.argsort(dates.to_numpy(), kind="stable")]
    cutoff = int(len(ordered) * 0.70)
    if cutoff == 0 or cutoff == len(ordered):
        raise ValueError("Need nonempty update and check partitions")
    return ordered.iloc[:cutoff].copy(), ordered.iloc[cutoff:].copy()


def _score(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def decision_pending(monitoring: dict, champion_version: int, versions: set[int]):
    pending = []
    groups = monitoring["mae_by_group"]
    if set(groups) != ZONES:
        raise ValueError("MAE groups must be City, Highway and Industrial")
    for value in list(groups.values()) + [monitoring["mae_v1_on_check"], monitoring["mae_v2_on_check"]]:
        if value is not None and not _score(value):
            raise ValueError("MAE values must be finite, nonnegative numbers")
    if any(value is None for value in groups.values()):
        pending.append("Model lead: v1 MAE for all three zones")
    elif monitoring["worst_served_group"] not in groups or not math.isclose(
            groups[monitoring["worst_served_group"]], max(groups.values()), rel_tol=1e-12):
        raise ValueError("worst_served_group does not have the highest MAE")
    if 2 not in versions:
        pending.append("Model lead: registered v2 and its MLflow artifacts")
    v1, v2 = monitoring["mae_v1_on_check"], monitoring["mae_v2_on_check"]
    decision = monitoring["decision"]
    if v1 is None or v2 is None or decision is None:
        pending.append("Model lead: same last-30% v1/v2 scores and promotion decision")
        if decision is not None and decision not in {"promote", "keep"}:
            raise ValueError("decision must be promote or keep")
    else:
        threshold = 0.85 * v1
        qualifies = v1 > 0 and (v2 <= threshold or math.isclose(v2, threshold, rel_tol=1e-12))
        expected = "promote" if qualifies else "keep"
        if decision != expected or champion_version != (2 if qualifies else 1):
            raise ValueError("Decision / champion violates MP299's 15% promotion rule")
    if champion_version != 1 and (decision != "promote" or v1 is None or v2 is None):
        raise ValueError("A promoted champion needs a completed, qualifying comparison")
    return pending


def check_holdout(frame, holdout, expected):
    if list(frame.columns) != ["record_id", "prediction"]:
        raise ValueError("Holdout output must have exactly record_id,prediction")
    if (len(frame) != len(holdout) or frame.record_id.duplicated().any()
            or frame.record_id.tolist() != holdout.record_id.tolist()):
        raise ValueError("Holdout record IDs must match every source row, in source order")
    actual = frame.prediction.to_numpy(dtype=float)
    if not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=1e-10, atol=1e-6):
        raise ValueError("Holdout predictions differ from the selected champion")


def _compare_later(later, models, params, monitoring):
    features = params["features"]["numeric"] + params["features"]["categorical"]
    target, group = params["data"]["target"], params["data"]["group_col"]
    scores = {}
    for zone, rows in later.groupby(group):
        scores[zone] = float(np.mean(np.abs(rows[target].to_numpy() - models[1].predict(rows[features]))))
    if set(scores) != ZONES:
        raise ValueError("later.csv is missing an expected zone")
    for zone, score in scores.items():
        saved = monitoring["mae_by_group"][zone]
        if saved is not None and not math.isclose(score, saved, rel_tol=1e-6, abs_tol=1e-4):
            raise ValueError(f"{zone}: recorded MAE differs from v1 on original later.csv")
    update, check = chronological_split(later, params["data"]["date_col"])
    evaluation = {}
    for version, model in models.items():
        mae = float(np.mean(np.abs(check[target].to_numpy() - model.predict(check[features]))))
        if not math.isfinite(mae):
            raise ValueError("Non-finite model evaluation")
        evaluation[f"mae_v{version}_on_check"] = mae
        saved = monitoring[f"mae_v{version}_on_check"]
        if saved is not None and not math.isclose(mae, saved, rel_tol=1e-6, abs_tol=1e-4):
            raise ValueError(f"v{version}: recorded MAE differs on identical last-30% rows")
    return {"mae_by_group": scores, **evaluation, "update_rows": len(update), "check_rows": len(check),
            "update_ids_sha256": hashlib.sha256(json.dumps(update.record_id.tolist()).encode()).hexdigest(),
            "check_ids_sha256": hashlib.sha256(json.dumps(check.record_id.tolist()).encode()).hexdigest(),
            "split_policy": "stable date sort; first floor(0.70*N) update, remaining check"}


def final_check(root: Path = ROOT, with_data: bool = False):
    params = load_params(root / "params.yaml")
    findings = yaml.safe_load((root / "reports/findings.yaml").read_text())
    evidence = json.loads((root / "reports/ops-stage4-drift.json").read_text())
    numeric = params["features"]["numeric"]
    verify_saved_drift(evidence, findings, json.loads((root / "reports/psi.json").read_text()), numeric)
    if evidence["train_sha256"] != params["training"]["expected_data_sha256"]:
        raise ValueError("PSI evidence refers to a different training file")
    features = numeric + params["features"]["categorical"]
    holdout = pd.read_csv(root / params["data"]["holdout"])
    pipeline = joblib.load(root / "models/model.joblib")
    local_predictions = pipeline.predict(holdout[features])
    if not np.isfinite(local_predictions).all():
        raise ValueError("Selected model produced non-finite holdout output")
    old_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri("sqlite:///" + (root / "mlflow.db").as_posix())
        client = MlflowClient()
        name = params["training"]["registered_model_name"]
        if findings["tracking"]["registered_model_name"] != name:
            raise ValueError("Registry name and findings disagree")
        champion = client.get_model_version_by_alias(name, "champion")
        version = int(champion.version)
        if findings["tracking"]["champion_version"] != version:
            raise ValueError("Champion version and findings disagree")
        versions = {int(v.version) for v in client.search_model_versions(f"name='{name}'")}
        pending = decision_pending(findings["monitoring"], version, versions)
        selected = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        if not np.allclose(selected.predict(holdout[features]), local_predictions, rtol=1e-10, atol=1e-6):
            raise ValueError("models/model.joblib differs from registry champion on holdout rows")
        summary = json.loads((root / "reports/training_results.json").read_text())
        v1 = client.get_model_version(name, "1")
        if v1.run_id != summary["best"]["run_id"]:
            raise ValueError("Registered v1 no longer matches the preserved Stage 2 run")
        models = {}
        for number in sorted({1, 2} & versions):
            model_version = client.get_model_version(name, str(number))
            run = client.get_run(model_version.run_id)
            if run.data.params.get("data_sha256") != evidence["train_sha256"]:
                raise ValueError(f"v{number} run is missing the original training hash")
            if not any("mae" in k.lower() and _score(v) for k, v in run.data.metrics.items()):
                raise ValueError(f"v{number} run is missing a finite MAE metric")
            # A kept v1 must not hide a missing/broken v2 comparison artifact.
            models[number] = mlflow.sklearn.load_model(f"models:/{name}/{number}")
            predictions = np.asarray(models[number].predict(holdout[features]), dtype=float)
            if predictions.shape != (len(holdout),) or not np.isfinite(predictions).all():
                raise ValueError(f"v{number} artifact cannot predict the holdout inputs")
        data_evaluation = None
        if with_data:
            audit_repository(root)  # Original DVC bytes and all PSI values are recalculated.
            data_evaluation = _compare_later(pd.read_csv(root / params["data"]["later"]), models,
                                             params, findings["monitoring"])
    finally:
        mlflow.set_tracking_uri(old_uri)
    predictions_path = root / "predictions/holdout_predictions.csv"
    if predictions_path.exists():
        check_holdout(pd.read_csv(predictions_path), holdout, local_predictions)
    else:
        pending.append("Model lead: predictions/holdout_predictions.csv from the selected champion")
    return {"status": "pending" if pending else "passed", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "pending": pending, "champion_version": version, "champion_run_id": champion.run_id,
            "model_sha256": hashlib.sha256((root / "models/model.joblib").read_bytes()).hexdigest(),
            "champion_matches_shipped_model_on_holdout": True, "holdout_rows": len(holdout),
            "raw_data_recomputed": with_data, "data_evaluation": data_evaluation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-data", action="store_true", help="Recompute from original local CSVs")
    parser.add_argument("--allow-pending", action="store_true", help="Preflight only; permit missing team outputs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = final_check(with_data=args.with_data)
    except (ValueError, AssertionError, KeyError, OSError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        raise SystemExit(1)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered)
    raise SystemExit(0 if result["status"] == "passed" or args.allow_pending else 2)


if __name__ == "__main__":
    main()
