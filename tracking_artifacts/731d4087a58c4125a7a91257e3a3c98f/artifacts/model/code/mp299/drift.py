"""Drift check: PSI (Population Stability Index) per numeric column.

Reference = cleaned train.csv (Jan-Jun 2026), current = later.csv (Jul-Aug 2026).
10 bins, edges taken from the reference data. Tied quantiles fall back to
equal-width bins so discrete/count features still use exactly ten bins.

    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%)

Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 big shift.

Run from the repo root:   python -m mp299.drift
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mp299.cleaning import clean
from mp299.config import ROOT, data_path, load_params

EPS = 1e-4  # stops log(0) when a bin is empty


def _values(series: pd.Series) -> np.ndarray:
    values = series.dropna().to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("PSI needs nonempty, finite numeric observations")
    return values


def bin_edges(reference: pd.Series, bins: int = 10, method: str = "quantile") -> np.ndarray:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer of at least two")
    if method not in {"quantile", "width"}:
        raise ValueError("method must be quantile or width")
    ref = _values(reference)
    if method == "quantile":
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    else:
        edges = np.array([])
    if len(edges) != bins + 1:
        lo, hi = ref.min(), ref.max()
        if lo == hi:
            padding = max(abs(float(lo)) * 0.01, 0.5)
            lo, hi = lo - padding, hi + padding
        edges = np.linspace(lo, hi, bins + 1)
    if not np.all(np.diff(edges) > 0):
        raise ValueError("Reference range cannot produce distinct bin edges")
    edges[0], edges[-1] = -np.inf, np.inf     # catch values outside the reference range
    return edges


def psi(reference: pd.Series, current: pd.Series, bins: int = 10, method: str = "quantile") -> float:
    edges = bin_edges(reference, bins, method)
    ref, cur = _values(reference), _values(current)
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
              bins: int = 10, method: str = "quantile") -> dict[str, float]:
    return {c: round(psi(reference[c], current[c], bins, method), 4) for c in columns}


def main() -> None:
    params = load_params()
    train, _ = clean(pd.read_csv(data_path("train", params)), params)
    later = pd.read_csv(data_path("later", params))
    numeric = params["features"]["numeric"]

    table = psi_table(train, later, numeric)
    worst = max(table, key=table.get)

    out = ROOT / "reports" / "psi.json"
    out.write_text(json.dumps({"psi": table, "most_drifted_feature": worst}, indent=2))
    for c, v in sorted(table.items(), key=lambda kv: -kv[1]):
        flag = "BIG" if v > 0.25 else "moderate" if v > 0.1 else "stable"
        print(f"{c:22s} {v:8.4f}  {flag}")
    print(f"most drifted: {worst}   (saved {out.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
