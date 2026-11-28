"""Check time isolation, the promotion boundary and actual saved v2 evidence."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from mp299.config import load_params
from mp299.retrain import fit_frames, fit_pipeline, ids_hash, promotion_decision, run_retraining

ROOT = Path(__file__).resolve().parents[1]


def small_frames():
    base = pd.DataFrame({
        "record_id": ["T1", "T2", "T3"], "date": ["2026-01-01"] * 3,
        "highway_distance_km": [2., 3., 4.], "nearby_pumps": [2, 4, 6],
        "price_rs": [95., 96., 97.], "trucks_passing": [200, 300, 400],
        "temp_c": [20., 21., 22.], "staff": [3, 5, 999],
        "ownership": ["private"] * 3, "zone": ["City"] * 3,
        "litres_per_day": [10000., 12000., 14000.],
    })
    later = pd.concat([base.iloc[:1]] * 10, ignore_index=True)
    later["record_id"] = [f"L{i}" for i in range(10)]
    later["date"] = pd.date_range("2026-07-01", periods=10).strftime("%Y-%m-%d")
    later["staff"] = list(range(10, 20))
    later["litres_per_day"] = np.arange(10) * 100. + 10000
    return base, later


def test_future_check_rows_cannot_change_fitted_preprocessing_or_predictions():
    params = load_params()
    raw, later = small_frames()
    original = raw.copy(deep=True)
    base, update, check = fit_frames(raw, later, params)
    assert len(update) == 7 and len(check) == 3
    model = fit_pipeline(pd.concat([base, update], ignore_index=True), params, params["training"]["candidates"][0])
    imputer = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"]
    assert imputer.statistics_[-1] == 12  # Median of 3,5,10,11,12,13,14,15,16.
    changed = later.copy()
    changed.loc[check.index, ["staff", "litres_per_day"]] = 1e9
    new_base, new_update, _ = fit_frames(raw, changed, params)
    repeated = fit_pipeline(pd.concat([new_base, new_update], ignore_index=True), params, params["training"]["candidates"][0])
    np.testing.assert_allclose(model.predict(base), repeated.predict(base))
    pd.testing.assert_frame_equal(raw, original)


@pytest.mark.parametrize("v1,v2,expected", [(100., 85., "promote"), (100., 85.001, "keep"),
                                          (100., 100., "keep"), (0., 0., "keep")])
def test_promotion_rule(v1, v2, expected):
    assert promotion_decision(v1, v2) == expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.])
def test_nonfinite_or_negative_mae_is_rejected(bad):
    with pytest.raises(ValueError):
        promotion_decision(100., bad)


def test_saved_v2_split_and_artifact_match_the_logged_evidence():
    report = json.loads((ROOT / "reports/retraining_results.json").read_text())
    split = report["split"]
    fit_ids, check_ids = set(split["final_fit_ids"]), set(split["check_ids"])
    assert fit_ids.isdisjoint(check_ids)
    assert len(fit_ids) == report["fit_rows"] == 1210
    assert len(split["update_ids"]) == report["update_rows"] == 210
    assert len(check_ids) == report["check_rows"] == 90
    assert set(split["selection_validation_ids"]).issubset(split["update_ids"])
    assert set(split["selection_fit_later_ids"]).isdisjoint(split["selection_validation_ids"])
    assert ids_hash(split["update_ids"]) == report["update_ids_sha256"]
    assert ids_hash(split["check_ids"]) == report["check_ids_sha256"]
    assert ids_hash(split) == report["split_sha256"]
    path = ROOT / "tracking_artifacts" / report["v2_run_id"] / "artifacts/split.json"
    assert json.loads(path.read_text()) == split
    assert report["selected_candidate"]["selection_mae"] == min(c["selection_mae"] for c in report["candidates"])
    assert report["decision"] == promotion_decision(report["mae_v1_on_check"], report["mae_v2_on_check"])
    original = json.loads((ROOT / "reports/training_results.json").read_text())
    assert hashlib.sha256((ROOT / "models/model_v1.joblib").read_bytes()).hexdigest() == original["model_sha256"]
    assert hashlib.sha256((ROOT / "models/model_v2.joblib").read_bytes()).hexdigest() == report["model_v2_sha256"]
    assert hashlib.sha256((ROOT / "predictions/holdout_predictions.csv").read_bytes()).hexdigest() == report["holdout_sha256"]
    model = joblib.load(ROOT / "models/model_v2.joblib")
    numeric = model.named_steps["preprocess"].named_transformers_["numeric"]
    assert int(numeric.named_steps["scale"].n_samples_seen_) == report["preprocessing"]["fitted_rows"] == 1210
    np.testing.assert_allclose(numeric.named_steps["impute"].statistics_, list(report["preprocessing"]["numeric_medians"].values()))


def test_completed_retraining_refuses_a_third_version_without_mutating_database(monkeypatch):
    import importlib
    module = importlib.import_module("mp299.retrain")
    params = load_params()
    monkeypatch.setattr(module, "audit_repository", lambda root: {
        "train_sha256": params["training"]["expected_data_sha256"],
        "later_sha256": params["retraining"]["expected_later_sha256"],
    })
    before = hashlib.sha256((ROOT / "mlflow.db").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Expected only v1"):
        run_retraining()
    assert hashlib.sha256((ROOT / "mlflow.db").read_bytes()).hexdigest() == before
