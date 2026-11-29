# Stage 4 Ops verification — G119 / MP299

Owner: Aryan Bansal (`Aryan-bnsl`, S24CSEU1801). Prepared with AI assistance.
Verified against main `4efa8d4b49b496687180f76eb211748f4eb9163b` on
29 November 2026 (IST). This records the original Ops handoff and the final repository readiness update below; individual course submission is separate.

## Drift verified from the original files

Original training SHA256:
`7d5e7fb87a385182fc2a2372e6cd4a5f8b48220316b37160299e895cc8e86711`.
Both raw files were checked against their DVC MD5 and byte counts before use.
The audit calls Yash's cleaning function on a copy of training data (1,000
rows), and compares it with the original, clean later data (300 rows).
Raw files are never overwritten or committed.

The initial quantile implementation collapsed repeated boundaries for
`nearby_pumps` into nine bins. It now falls back to ten equal-width,
reference-derived bins when quantiles tie. The other five columns retain
ten quantile bins. Constant reference columns also have a defined ten-bin
fallback. Outer boundaries are infinite, so observations beyond the reference
range are counted. NaNs are excluded; empty/non-finite inputs fail explicitly.
Each fraction is floored at `1e-4`, consistently with the original implementation;
fractions are not renormalized after flooring.

| Numeric feature | Verified 10-bin PSI |
| --- | ---: |
| highway_distance_km | 0.0378 |
| nearby_pumps | **0.1527** |
| price_rs | 0.0578 |
| trucks_passing | 0.0291 |
| temp_c | **3.5073** |
| staff | 0.0790 |

`temp_c` remains most drifted. The old nine-bin `nearby_pumps` result was
0.0898; both `reports/psi.json` and the PSI section of `reports/findings.yaml`
now use 0.1527. Data findings and model-owned evaluation/decision fields are
preserved. `reports/ops-stage4-drift.json` records the nine interior edges,
ten bin counts for both distributions, unrounded PSI, hashes and row counts.
A second implementation counts bins with comparisons and calculates PSI using
scalar arithmetic; it agrees with the production histogram calculation.

## Model lead handoff

Sakshi owns retraining, MLflow v2 registration, promotion and final holdout
output. No model fitting, registry mutation, promotion or holdout generation
is performed by the Ops checker.

`python -m mp299_ops.final_check --with-data` recalculates v1's group MAE and
v1/v2 MAE on the exact same check rows whenever v2 is available. The shared
`chronological_split` helper uses a stable ascending date sort: first 210 rows
for updating, remaining 90 for checking. Equal-date records retain source
order, so the split is reproducible. With ties the partition dates can overlap;
the contract specifies a row split after date sorting, not a date-group split.
The report includes hashes of ordered partition IDs for comparison with the
Model lead's split evidence.

The existing v1 independently produced these handoff values:

| Zone | v1 MAE on all 300 later rows (L/day) |
| --- | ---: |
| City | 1898.925988 |
| Highway | 1817.975584 |
| Industrial | 8987.680732 |

Industrial is worst served. On the held-back last 90 rows, v1 MAE is
4180.815077 L/day. These measured values are in
`reports/ops-stage4-readiness.json`; the Model lead's findings fields remain
pending until her comparison and handoff are committed.

For v2 the Model lead must fit learned preprocessing only on cleaned training
rows plus the first 210 later rows. The final 90 rows must stay out of fitting
and model selection. The Ops checker verifies recorded evaluation scores
against registry models and source data; it cannot prove which rows a model
was trained on. Preserve the training split IDs and preprocessing evidence.

## Final consistency gate

The checker verifies:

- Exactly six PSI entries, ten bins each, counted rows, and matching findings.
- Registry champion version agrees with findings and the shipped pipeline
  agrees with that champion on every one of the 250 holdout inputs.
- Registered v1 still points to the preserved Stage 2 winning run; registered
  v1/v2 runs contain the original training hash and a finite MAE metric. Both
  version artifacts must load and produce finite holdout output, even if v1
  is retained.
- All zone scores are finite/nonnegative; the recorded worst zone has maximal
  MAE; the decision and champion obey the **15%** reduction rule. A zero-error
  v1 stays selected. Merely deciding to keep v1 does not remove the requirement
  to register and evaluate v2.
- If a holdout output exists, its two columns, ordered record IDs, row count,
  finite predictions and equality with the selected champion all match.
- With `--with-data`, raw file fingerprints, PSI and group/check MAE are
  recalculated. No raw CSVs are needed for the normal CI preflight.

Exit codes: **0** passed, **2** incomplete, **1** inconsistent evidence.
`--allow-pending` permits an incomplete preflight to exit zero while still
printing `status: pending` and the missing work. It never suppresses a failed
consistency check. A green preflight is not a final readiness claim.

Historical blockers at the original Ops handoff: registered v2/artifacts, completed model evaluation and promotion fields, and `predictions/holdout_predictions.csv` had not arrived.
At that handoff, the shipped model and registry consistently selected v1. No v2 result,
promotion decision or final holdout artifact is invented.

After Sakshi's commit, Aaryan owns selected-model API integration. If v2 is
promoted, update the Stage 3 `mp299.service_smoke` and tracking tests that
currently deliberately pin v1; retain their historical v1 provenance checks
and add selected-champion checks. The new Ops gate already supports either
v1 or v2. Rebuild and smoke-test the image with the final selected artifact.

## Reproduce

Python 3.12, pinned `requirements.txt`, repository root:

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src
# Restore the unchanged original CSVs from the group's ZIP into data/raw/.
python -m mp299.drift
python -m mp299_ops.monitoring
python -m mp299_ops.final_check --with-data --output reports/ops-stage4-readiness.json
# Exit 0 is expected with the completed artifacts and matching original data.
python -m pytest -q
python -m mp299_ops.deployment
python -m mp299.service_smoke
```

For CI-style preflight without raw files:

```bash
PYTHONPATH=src python -m mp299_ops.final_check --allow-pending
```

Local validation passed **63 tests**, the Kubernetes contract checker and the
current v1 API/joblib/champion smoke test (16220.040503070559 L/day).

The push workflow runs the full tests, Kubernetes contract checker and this
preflight, then builds `mp299-api:1.0` and checks real HTTP health/prediction
against the current champion. Docker is unavailable in this local workspace;
container results come from GitHub Actions. Kubernetes YAML is validated
locally and in CI, not applied to a cluster.

## Viva notes

PSI input distribution ka change measure karta hai; high PSI akela retraining
ya promotion approve nahi karta. Bins training reference se bante hain, later
se nahi. Count features mein repeated quantiles mile toh ten equal-width bins
use kiye, taaki rows lose na hon aur exactly ten bins rahen. Temperature sabse
zyada shift hua. Model ko last 30% rows pe compare karna hai; v2 ka MAE 15%
kam ho tabhi champion badlega. Checker read-only hai, registry ya model change
nahi karta. Green CI technical checks dikhata hai; pending model outputs ke
saath final submission ready nahi bolte.

## Final repository readiness update — 29 November 2026 (IST)

The Model lead's commit `1975cefdd737ff0771f19a36a1a3d38296460701` resolves the historical blockers above. The committed findings select champion v2, with check MAE 2850.265102 L/day versus 4180.815077 for v1 (31.8251% reduction, exceeding the 15% requirement). The README records 250 holdout predictions and a completed readiness gate. The [GitHub Actions run for that commit](https://github.com/YashBansal26/G119-MP299-fuel-sales-mlops/actions/runs/46189206600) concluded successfully.

For the final checkout, use `PYTHONPATH=src python -m mp299_ops.final_check` without `--allow-pending`, followed by the service smoke test and deployment contract checker. The earlier v1 handoff scores and evidence above are historical and preserved. This documentation update is based on committed evidence and CI status, with AI assistance; it does not claim a new local run against the original CSVs or a live Kubernetes deployment. Each member must still complete their own course submission form.
