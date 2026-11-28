"""Ops regression tests use synthetic data, never the uncommitted raw CSVs."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mp299.drift import bin_edges, psi
from mp299_ops.final_check import (check_holdout, chronological_split, decision_pending,
                                   final_check)
from mp299_ops.monitoring import audit_distributions, verify_saved_drift

ROOT = Path(__file__).resolve().parents[1]


def test_tied_count_quantiles_still_have_ten_bins_and_count_outliers():
    reference = pd.Series([0] * 30 + [1] * 30 + [2] * 40)
    current = pd.Series([-10, 0, 1, 2, 20])
    assert len(bin_edges(reference)) == 11
    report = audit_distributions(pd.DataFrame({"count": reference}),
                                 pd.DataFrame({"count": current}), ["count"])
    counts = report["features"]["count"]
    assert len(counts["reference_counts"]) == 10
    assert sum(counts["current_counts"]) == 5
    assert counts["current_counts"][0] == 2  # -10 and zero, including the lower boundary
    assert counts["current_counts"][-1] == 2  # 2 and 20, including beyond the training max
    assert counts["method"] == "width_fallback"


def test_constant_reference_is_defined_and_shift_is_detected():
    reference = pd.Series([7.] * 100)
    assert psi(reference, reference) == 0
    assert psi(reference, pd.Series([70.] * 10)) > 1
    assert len(bin_edges(reference)) == 11


@pytest.mark.parametrize("reference,current", [([], [1]), ([1], []), ([np.nan], [1]),
                                                ([1, np.inf], [1]), ([1], [-np.inf])])
def test_invalid_psi_inputs_fail_clearly(reference, current):
    with pytest.raises(ValueError, match="finite"):
        psi(pd.Series(reference), pd.Series(current))


def test_independent_audit_detects_reference_based_temperature_shift():
    reference = pd.DataFrame({"temperature": np.arange(100), "stable": np.arange(100)})
    current = pd.DataFrame({"temperature": np.arange(100) + 200, "stable": np.arange(100)})
    report = audit_distributions(reference, current, ["temperature", "stable"])
    assert report["psi"]["stable"] == 0
    assert report["most_drifted_feature"] == "temperature"
    assert report["features"]["temperature"]["current_counts"][-1] == 100


def test_saved_evidence_disagrees_if_findings_are_stale():
    evidence = json.loads((ROOT / "reports/ops-stage4-drift.json").read_text())
    findings = yaml.safe_load((ROOT / "reports/findings.yaml").read_text())
    saved = json.loads((ROOT / "reports/psi.json").read_text())
    numeric = list(evidence["features"])
    verify_saved_drift(evidence, findings, saved, numeric)
    findings["monitoring"]["psi"]["nearby_pumps"] = 0.0898  # old nine-bin result
    with pytest.raises(ValueError, match="disagree"):
        verify_saved_drift(evidence, findings, saved, numeric)
    changed = copy.deepcopy(evidence)
    changed["features"]["staff"]["current_counts"][0] += 1
    with pytest.raises(ValueError, match="row counts"):
        verify_saved_drift(changed, yaml.safe_load((ROOT / "reports/findings.yaml").read_text()), saved, numeric)


def test_time_split_is_stable_at_equal_dates_and_keeps_future_rows_out():
    later = pd.DataFrame({"date": ["2026-07-03", "2026-07-01", "2026-07-01", "2026-07-02",
                                    "2026-07-06", "2026-07-04", "2026-07-05", "2026-07-08",
                                    "2026-07-07", "2026-07-09"], "record_id": list("abcdefghij")})
    original = later.copy(deep=True)
    update, check = chronological_split(later)
    assert update.record_id.tolist() == list("bcdafge")
    assert check.record_id.tolist() == list("ihj")
    assert set(update.record_id).isdisjoint(check.record_id)
    pd.testing.assert_frame_equal(later, original)
    later.loc[0, "date"] = None
    with pytest.raises(ValueError, match="missing"):
        chronological_split(later)


def completed_monitoring(v2=85., decision="promote"):
    return {"mae_by_group": {"City": 1., "Highway": 3., "Industrial": 2.},
            "worst_served_group": "Highway", "mae_v1_on_check": 100.,
            "mae_v2_on_check": v2, "decision": decision}


def test_promotion_requires_fifteen_percent_on_the_check_partition():
    assert decision_pending(completed_monitoring(), 2, {1, 2}) == []
    assert decision_pending(completed_monitoring(85.001, "keep"), 1, {1, 2}) == []
    with pytest.raises(ValueError, match="15%"):
        decision_pending(completed_monitoring(85.001), 2, {1, 2})
    with pytest.raises(ValueError, match="15%"):
        decision_pending(completed_monitoring(), 1, {1, 2})


def test_missing_v2_cannot_be_marked_complete_even_when_keep_was_selected():
    pending = decision_pending(completed_monitoring(100., "keep"), 1, {1})
    assert any("registered v2" in value for value in pending)


@pytest.mark.parametrize("field,value", [("mae_v1_on_check", float("nan")),
                                          ("mae_v2_on_check", -1),
                                          ("mae_v2_on_check", True),
                                          ("worst_served_group", "City")])
def test_inconsistent_evaluation_is_rejected(field, value):
    monitoring = completed_monitoring()
    monitoring[field] = value
    with pytest.raises(ValueError):
        decision_pending(monitoring, 2, {1, 2})


def test_holdout_requires_all_source_ids_and_current_champion_output():
    holdout = pd.DataFrame({"record_id": ["a", "b"]})
    expected = np.array([1.25, 2.5])
    good = pd.DataFrame({"record_id": ["a", "b"], "prediction": expected})
    check_holdout(good, holdout, expected)
    for bad in (good.iloc[::-1], good.iloc[:1], good.assign(prediction=[1., 2.]),
                good.assign(prediction=[np.inf, 2.5]), good.assign(extra=1)):
        with pytest.raises(ValueError):
            check_holdout(bad, holdout, expected)


def test_current_registry_and_shipped_model_can_be_audited_without_raw_csvs():
    result = final_check()
    assert result["champion_matches_shipped_model_on_holdout"]
    assert result["holdout_rows"] == 250
    assert not result["raw_data_recomputed"]
    assert result["status"] in {"pending", "passed"}


def test_cli_never_calls_pending_work_submission_ready():
    # Status, rather than --allow-pending, determines final readiness.
    result = subprocess.run([sys.executable, "-m", "mp299_ops.final_check"],
                            cwd=ROOT, capture_output=True, text=True)
    report = json.loads(result.stdout)
    assert result.returncode == (2 if report["status"] == "pending" else 0)
    assert bool(report["pending"]) == (report["status"] == "pending")


def test_kept_v1_cannot_hide_a_broken_registered_v2_artifact(monkeypatch):
    import importlib
    from types import SimpleNamespace

    checks = importlib.import_module('mp299_ops.final_check')
    real_factory = checks.MlflowClient
    real_loader = checks.mlflow.sklearn.load_model

    class WithBrokenV2:
        def __init__(self):
            self.actual = real_factory()

        def __getattr__(self, name):
            return getattr(self.actual, name)

        def search_model_versions(self, query):
            return [SimpleNamespace(version='1'), SimpleNamespace(version='2')]

        def get_model_version(self, name, version):
            return self.actual.get_model_version(name, '1')  # same valid run metadata

    def load(uri):
        if uri.endswith('/2'):
            raise FileNotFoundError('missing candidate artifact')
        return real_loader(uri)

    monkeypatch.setattr(checks, 'MlflowClient', WithBrokenV2)
    monkeypatch.setattr(checks.mlflow.sklearn, 'load_model', load)
    with pytest.raises(FileNotFoundError, match='missing candidate artifact'):
        checks.final_check()
