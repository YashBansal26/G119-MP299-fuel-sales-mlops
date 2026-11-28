"""Stage 4: select inside the update data, refit v2, compare once and publish."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from mp299.config import ROOT, load_params
from mp299.modeling import build_pipeline, repair_training_rows
from mp299.train import model_signature
from mp299.validation import validate_features
from mp299_ops.final_check import check_holdout, chronological_split
from mp299_ops.monitoring import audit_repository


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def make_tracking_portable(root, experiment_name, artifact_root):
    """Relocate this local experiment's paths without changing any run data."""
    with sqlite3.connect(root / "mlflow.db") as db:
        experiment_id, location = db.execute(
            "SELECT experiment_id,artifact_location FROM experiments WHERE name=?", (experiment_name,)
        ).fetchone()
        if not location.replace("\\", "/").rstrip("/").endswith(artifact_root):
            raise ValueError("Unexpected artifact store; refusing to rewrite external storage")
        for run_id, uri in db.execute("SELECT run_uuid,artifact_uri FROM runs WHERE experiment_id=?", (experiment_id,)).fetchall():
            relative = f"{artifact_root}/{run_id}/artifacts"
            if not uri.replace("\\", "/").endswith(relative) or not (root / relative).is_dir():
                raise ValueError(f"Missing/unexpected artifacts for run {run_id}")
            db.execute("UPDATE runs SET artifact_uri=? WHERE run_uuid=?", (relative, run_id))
        db.execute("UPDATE experiments SET artifact_location=? WHERE experiment_id=?", (artifact_root, experiment_id))
        # The unused default experiment has no run artifacts to relocate.
        db.execute("UPDATE experiments SET artifact_location='mlruns/0' WHERE experiment_id=0 AND NOT EXISTS (SELECT 1 FROM runs WHERE experiment_id=0)")


def promotion_decision(v1_mae, v2_mae, minimum_improvement=0.15):
    if any(not math.isfinite(v) or v < 0 for v in (v1_mae, v2_mae)):
        raise ValueError("MAE must be finite and nonnegative")
    threshold = (1 - minimum_improvement) * v1_mae
    qualifies = v1_mae > 0 and (v2_mae <= threshold or math.isclose(v2_mae, threshold, rel_tol=1e-12))
    return "promote" if qualifies else "keep"


def fit_frames(raw_train, later, params):
    """Return repaired base rows and disjoint, stable-date update/check rows."""
    base = repair_training_rows(raw_train, params)
    update, check = chronological_split(later, params["data"]["date_col"])
    id_col = params["data"]["id_col"]
    all_ids = pd.concat([base[id_col], update[id_col], check[id_col]])
    if all_ids.duplicated().any():
        raise ValueError("Training/update/check record IDs must be unique and disjoint")
    return base, update, check


def fit_pipeline(rows, params, candidate):
    features = params["features"]["numeric"] + params["features"]["categorical"]
    model = build_pipeline(params, candidate)
    model.fit(rows[features], rows[params["data"]["target"]])
    return model


def preprocessing_evidence(model, params):
    numeric = model.named_steps["preprocess"].named_transformers_["numeric"]
    return {
        "numeric_medians": dict(zip(params["features"]["numeric"], numeric.named_steps["impute"].statistics_.tolist())),
        "numeric_scaler_means": dict(zip(params["features"]["numeric"], numeric.named_steps["scale"].mean_.tolist())),
        "fitted_rows": int(numeric.named_steps["scale"].n_samples_seen_),
    }


def update_findings(path, groups, v1_mae, v2_mae, decision, version):
    text = path.read_text(encoding="utf-8")
    values = {"champion_version": version, "worst_served_group": max(groups, key=groups.get),
              "mae_v1_on_check": v1_mae, "mae_v2_on_check": v2_mae, "decision": decision}
    values.update({f"'{zone}'": value for zone, value in groups.items()})
    for key, value in values.items():
        text, count = re.subn(rf"(?m)^( +{re.escape(key)}:)[^\r\n]*", lambda m: m[1] + " " + json.dumps(value), text)
        if count != 1:
            raise ValueError(f"Expected one findings key: {key}")
    path.write_text(text, encoding="utf-8")


def run_retraining(root=ROOT):
    root = Path(root).resolve()
    if Path.cwd().resolve() != root:
        raise ValueError("Run from the repository root for portable registry artifacts")
    params = load_params(root / "params.yaml")
    data, cfg, settings = params["data"], params["retraining"], params["training"]
    if cfg["minimum_improvement"] != 0.15:
        raise ValueError("MP299 requires exactly a 15% promotion threshold")
    audit = audit_repository(root)  # Verify DVC bytes, SHA256 and existing PSI first.
    if audit["later_sha256"] != cfg["expected_later_sha256"]:
        raise ValueError("later.csv SHA256 does not match the original data")
    old_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri("sqlite:///" + (root / "mlflow.db").as_posix())
    client = MlflowClient()
    name = settings["registered_model_name"]
    try:
        versions = {int(v.version) for v in client.search_model_versions(f"name='{name}'")}
        if versions != {1}:
            raise ValueError("Expected only v1. Preserve existing Stage 4 evidence instead of creating v3.")
        make_tracking_portable(root, settings["experiment_name"], settings["artifact_location"])
        historical = json.loads((root / "reports/training_results.json").read_text())
        v1_version = client.get_model_version(name, "1")
        if v1_version.run_id != historical["best"]["run_id"] or digest(root / "models/model.joblib") != historical["model_sha256"]:
            raise ValueError("The starting v1 artifact/run differs from Stage 2")
        raw_train = pd.read_csv(root / data["train"])
        later = pd.read_csv(root / data["later"])
        if not validate_features(later).ok:
            raise ValueError("The original later.csv fails the feature contract")
        base, update, check = fit_frames(raw_train, later, params)
        features = params["features"]["numeric"] + params["features"]["categorical"]
        id_col, target = data["id_col"], data["target"]
        cutoff = int(len(update) * cfg["selection_update_fraction"])
        if not 0 < cutoff < len(update):
            raise ValueError("Selection needs nonempty training and validation partitions")
        selection_fit = pd.concat([base, update.iloc[:cutoff]], ignore_index=True)
        selection_valid = update.iloc[cutoff:]
        final_fit = pd.concat([base, update], ignore_index=True)
        split = {
            "base_training_ids": base[id_col].tolist(), "update_ids": update[id_col].tolist(),
            "check_ids": check[id_col].tolist(), "selection_fit_later_ids": update.iloc[:cutoff][id_col].tolist(),
            "selection_validation_ids": selection_valid[id_col].tolist(),
            "final_fit_ids": final_fit[id_col].tolist(),
        }
        split_hash = ids_hash(split)
        experiment = client.get_experiment_by_name(settings["experiment_name"])
        if experiment is None:
            raise ValueError("Stage 2 experiment is missing")
        common = {"data_sha256": audit["train_sha256"], "later_sha256": audit["later_sha256"],
                  "split_sha256": split_hash, "random_state": settings["random_state"]}
        packages = ["pandas", "numpy", "scikit-learn", "scipy", "mlflow-skinny", "joblib", "cloudpickle"]
        package_versions = {p: importlib.metadata.version(p) for p in packages}
        candidates = []
        # Model selection sees only the first 210 later rows; the 90-row check
        # target is never passed to fit or used to choose a model/settings.
        for candidate in settings["candidates"]:
            with mlflow.start_run(experiment_id=experiment.experiment_id,
                                  run_name="stage4-select-" + candidate["name"]) as run:
                model = fit_pipeline(selection_fit, params, candidate)
                mae = float(mean_absolute_error(selection_valid[target], model.predict(selection_valid[features])))
                mlflow.log_params({**common, "model": candidate["model"], **candidate["params"],
                                   "fit_rows": len(selection_fit), "selection_rows": len(selection_valid)})
                mlflow.log_metric("mae_selection", mae)
                mlflow.set_tags({"stage": "4", "purpose": "selection_inside_update_only", "group_id": "G119"})
                candidates.append({**candidate, "selection_mae": mae, "run_id": run.info.run_id})
                print(f"Selection {candidate['name']}: MAE={mae:.3f}", flush=True)
        chosen = min(candidates, key=lambda c: c["selection_mae"])
        v1 = mlflow.sklearn.load_model(f"models:/{name}/1")
        groups = {zone: float(mean_absolute_error(rows[target], v1.predict(rows[features])))
                  for zone, rows in later.groupby(data["group_col"])}
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="stage4-v2-final") as run:
            v2 = fit_pipeline(final_fit, params, chosen)
            # The one final comparison is made after model selection and fitting.
            mae_v1 = float(mean_absolute_error(check[target], v1.predict(check[features])))
            mae_v2 = float(mean_absolute_error(check[target], v2.predict(check[features])))
            decision = promotion_decision(mae_v1, mae_v2, cfg["minimum_improvement"])
            mlflow.log_params({**common, "model": chosen["model"], **chosen["params"],
                               "fit_rows": len(final_fit), "update_rows": len(update), "check_rows": len(check)})
            mlflow.log_metrics({"mae": mae_v2, "mae_v1_on_check": mae_v1,
                                "mae_selection": chosen["selection_mae"]})
            mlflow.set_tags({"stage": "4", "version": "v2", "decision": decision,
                             "group_id": "G119", "preprocessing_fit": "train_plus_first_70_percent_later"})
            mlflow.log_dict(split, "split.json")
            mlflow.log_dict(params, "settings.json")
            mlflow.log_dict(package_versions, "versions.json")
            mlflow.log_dict(preprocessing_evidence(v2, params), "preprocessing.json")
            mlflow.sklearn.log_model(v2, artifact_path="model", code_paths=[str(root / "src/mp299")],
                                    signature=model_signature(params),
                                    pip_requirements=[f"{p}=={v}" for p, v in package_versions.items()])
            v2_run_id = run.info.run_id
        registered = client.create_model_version(name,
            source=f"{settings['artifact_location']}/{v2_run_id}/artifacts/model", run_id=v2_run_id)
        if int(registered.version) != 2:
            raise RuntimeError("The retrained model must be registered as version 2")
        shutil.copy2(root / "models/model.joblib", root / "models/model_v1.joblib")
        joblib.dump(v2, root / "models/model_v2.joblib", compress=3)
        registered_v2 = mlflow.sklearn.load_model(f"models:/{name}/2")
        np.testing.assert_allclose(registered_v2.predict(check[features]), v2.predict(check[features]))
        version = 2 if decision == "promote" else 1
        client.set_registered_model_alias(name, "champion", version)
        shutil.copy2(root / f"models/model_v{version}.joblib", root / "models/model.joblib")
        champion = mlflow.sklearn.load_model(f"models:/{name}@champion")
        holdout = pd.read_csv(root / data["holdout"])
        predictions = champion.predict(holdout[features])
        output = pd.DataFrame({"record_id": holdout[id_col], "prediction": predictions})
        path = root / cfg["predictions"]
        path.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(path, index=False, lineterminator="\n")
        check_holdout(pd.read_csv(path), holdout, predictions)
        np.testing.assert_allclose(joblib.load(root / "models/model.joblib").predict(holdout[features]), predictions)
        update_findings(root / "reports/findings.yaml", groups, mae_v1, mae_v2, decision, version)
        result = {
            "status": "completed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            **common, "split": split, "update_ids_sha256": ids_hash(split["update_ids"]),
            "check_ids_sha256": ids_hash(split["check_ids"]), "fit_rows": len(final_fit),
            "update_rows": len(update), "check_rows": len(check), "candidates": candidates,
            "selected_candidate": chosen, "preprocessing": preprocessing_evidence(v2, params),
            "mae_by_group": groups, "worst_served_group": max(groups, key=groups.get),
            "mae_v1_on_check": mae_v1, "mae_v2_on_check": mae_v2,
            "relative_improvement": (mae_v1 - mae_v2) / mae_v1 if mae_v1 else 0.,
            "minimum_improvement": cfg["minimum_improvement"], "decision": decision,
            "registered_model_name": name, "v1_run_id": v1_version.run_id, "v2_run_id": v2_run_id,
            "champion_version": version, "champion_run_id": v2_run_id if version == 2 else v1_version.run_id,
            "model_v1_sha256": digest(root / "models/model_v1.joblib"),
            "model_v2_sha256": digest(root / "models/model_v2.joblib"),
            "model_sha256": digest(root / "models/model.joblib"),
            "holdout_rows": len(holdout), "holdout_sha256": digest(path), "versions": package_versions,
        }
        (root / cfg["results"]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({k: result[k] for k in ["mae_by_group", "mae_v1_on_check", "mae_v2_on_check",
                                                  "relative_improvement", "decision", "champion_version", "holdout_rows"]}, indent=2))
        return result
    finally:
        mlflow.set_tracking_uri(old_uri)


if __name__ == "__main__":
    run_retraining()
