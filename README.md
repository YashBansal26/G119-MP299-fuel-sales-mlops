# MP299 — Fuel Station Daily Sales (Dehradun)

SCSE3040 MLOps mini project.

| | |
|---|---|
| Group | **G119** |
| Problem | **MP299** — predict `litres_per_day` (regression, metric: MAE) |
| Faculty | Dr. Pulkit Dwivedi — Batch 59 |

## Members

| Enrolment no. | Name |
|---|---|
| S24CSEU0449 | Sakshi |
| S24CSEU0231 | Yash Bansal |
| S24CSEU1801 | Aryan Bansal |
| S24CSEU0076 | Aaryan |

## Data (tracked with DVC)

`data/raw/train.csv` and `data/raw/later.csv` are tracked by DVC; only their
`.dvc` files are in git. `data/raw/holdout_features.csv` is committed as is.

## Stage 1 — data problems found in `train.csv`

Run from the repository root:

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m mp299.data_checks     # Windows PowerShell: $env:PYTHONPATH="src"; python -m mp299.data_checks
pytest -q
```

| Problem | Present | Details |
|---|---|---|
| leaking_column | no | train has exactly the holdout columns + target |
| unit_mixup | no | every numeric column has the same range in City / Highway / Industrial |
| sentinel_value | **yes** | `staff = 999` in 66 rows (real range 3–20) |
| duplicate_rows | no | 0 exact copies, 0 copies apart from `record_id` |
| stuck_sensor | **yes** | `nearby_pumps = 6` on all 100 rows from 2026-04-06 to 2026-04-24 |
| target_typos | **yes** | 12 targets ≥ 101,170 L; next highest is 31,343 L (10× typos) |
| spelling_variants | no | `ownership` and `zone` have only clean levels |

## Stage 2 — cleaning and integration

The cleaning implementation is in `src/mp299/cleaning.py`, with its rules
and output paths in `params.yaml`. It converts the `staff = 999` sentinel
and the known stuck `nearby_pumps` window to missing values, repairs the
configured 10× target typos, and fills missing numeric values with training
medians. The function works on a copy of the input.

Place the unchanged original `train.csv` in `data/raw/`, then run:

```bash
PYTHONPATH=src python -m mp299.cleaning
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m mp299_ops.deployment
```

The cleaning command writes `data/processed/train_clean.csv` and
`data/processed/train_medians.json`; it does not overwrite the raw CSV.
The deployment checker validates the prepared Kubernetes configuration,
rather than starting an API or a cluster.

### Handoff and verified status — 23 November 2026

- **Data lead (Yash):** cleaning implementation and its in-memory tests are
  committed. The tests do not require the original CSVs.
- **Ops review (Aryan):** checked the cleaning entry point, configured output
  paths and the existing push-triggered CI. The
  [CI run for `1635f1a`](https://github.com/YashBansal26/G119-MP299-fuel-sales-mlops/actions/runs/45205615814)
  passed on GitHub. This documents an integration review, not model training.
- **Model lead (Sakshi):** six MLflow runs completed on a fixed 800/200
  train/validation split. Ridge (`alpha=10`) won with MAE **1008.179 L/day**
  (median baseline: 4471.195). The exact evaluated pipeline is saved in
  `models/model.joblib` and registered as `mp299-fuel-sales`, version **1**,
  alias **champion**. Tracking fields in `reports/findings.yaml` are filled.
  Numeric imputation, scaling and category encoding learn only from the
  training partition. See [the model handoff](docs/model-stage2.md).
- **Ops integration (Aryan):** Stage 3 now adds structured prediction logs,
  checks the Kubernetes contract in CI, and builds/smoke-tests the API image
  against the shipped champion. See [Stage 3 Ops](docs/ops-stage3.md).

This documentation update was prepared with AI assistance.

### Model training and tracking

Use Python 3.12 with `requirements.txt` installed. From the repository root:

```powershell
$env:PYTHONPATH="src"
python -m pytest -q
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The committed `mlflow.db` and `tracking_artifacts/` work together; keep both
when cloning or copying the project. The tests load `@champion` after copying
them into another directory, without requiring the original CSVs.

To reproduce training in a **fresh copy without existing v1 tracking/model
outputs**, place the unchanged original `train.csv` in `data/raw/` and run
`python -m mp299.train`. The command validates its SHA256 first. It refuses
to register another version if v1 already exists, preserving Stage 2 evidence.
The existing `mp299.cleaning` command exports a fully imputed exploration CSV;
training starts with raw data and applies the same fixed repair rules, then
fits its imputer within the split to prevent validation leakage.

## Stage 3 — data contract validation (Data Lead)

`src/mp299/validation.py` checks that a batch of feature rows (an API request,
`later.csv` or `holdout_features.csv`) is safe to send to the model.

- **Errors** (data unusable): missing columns, blanks, unknown `ownership` /
  `zone` values, the client's rules (`temp_c` above 75 °C, negative
  `highway_distance_km`), and the `staff = 999` sentinel.
- **Warnings** (usable, but different from training): values outside the range
  seen in cleaned `train.csv`, which is a drift hint.

```bash
PYTHONPATH=src python -m mp299.validation data/raw/holdout_features.csv
PYTHONPATH=src python -m pytest tests/test_validation.py -q
```

## Stage 3 — prediction service

From the repository root, install the requirements and start the API:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

In PowerShell, set `$env:PYTHONPATH = "src"` before running Uvicorn.

`GET /health` returns `{"status":"ok"}`. Use `POST /predict` with this JSON body:

```json
{
  "highway_distance_km": 2.5,
  "nearby_pumps": 4,
  "price_rs": 96.5,
  "trucks_passing": 350,
  "temp_c": 32,
  "staff": 6,
  "ownership": "private",
  "zone": "Highway"
}
```

The response contains a numeric `prediction` in litres per day.
Temperatures above 75 °C and negative highway distances return HTTP 422.
The API loads the committed `models/model.joblib` at startup.

To run in Docker:

```bash
docker build -t mp299-api:1.0 .
docker run --rm -p 8000:8000 mp299-api:1.0
```

### Model Lead smoke-test — 27 November 2026

The service prediction was checked against both the saved model file and
MLflow v1 `champion`. All three returned **16220.040503070559 L/day** for the
sample request above. Both TestClient and a real HTTP request to local Uvicorn
passed; the combined local test suite passed **31 tests**.

Repeat the check from the repository root:

```powershell
$env:PYTHONPATH="src"
python -m mp299.service_smoke
```

See [the Stage 3 model integration evidence](docs/model-stage3.md) for the
request, results, artifact identity checks and commands for a running API.

### Stage 3 Ops — 27 November 2026

The API writes one JSON event to stdout per successful prediction, with a
UTC timestamp, status, HTTP status code and elapsed milliseconds. Rejected
requests never invoke the model or produce prediction events. Model failures
produce an error event containing only the exception type and return a
generic HTTP 500 response. Request bodies and customer details are excluded.

GitHub Actions runs the combined tests and the MP299 Kubernetes checker,
builds `mp299-api:1.0`, starts it on runner-local port 8000, and reuses the
Model lead's HTTP smoke test to compare its prediction with the saved
pipeline and MLflow v1 champion. Container logs are printed before cleanup.
No Kubernetes cluster is deployed by this workflow.

See [the Ops verification commands and viva notes](docs/ops-stage3.md).
This Stage 3 Ops implementation and its tests were prepared with AI assistance.

## Stage 4 — drift monitoring (Data Lead)

`src/mp299/drift.py` measures PSI (Population Stability Index) for every
numeric feature, comparing cleaned `train.csv` (Jan–Jun 2026) with `later.csv`
(Jul–Aug 2026). It uses 10 bins whose edges come from the training data;
if repeated quantiles collapse the bins, it falls back to ten equal-width bins.

```bash
PYTHONPATH=src python -m mp299.drift      # writes reports/psi.json
PYTHONPATH=src python -m pytest tests/test_drift.py -q
```

| Feature | PSI | Reading |
|---|---:|---|
| `temp_c` | **3.5073** | big shift (rule of thumb: above 0.25) — hotter Jul–Aug weather |
| `nearby_pumps` | 0.1527 | moderate shift |
| `staff` | 0.0790 | stable |
| `price_rs` | 0.0578 | stable |
| `highway_distance_km` | 0.0378 | stable |
| `trucks_passing` | 0.0291 | stable |

`temp_c` is the most drifted feature. The `nearby_pumps` value was corrected
from 0.0898 to 0.1527 after Ops found the original quantile bins collapsed to
nine; see [the Stage 4 Ops report](docs/ops-stage4.md). The PSI section of
`reports/findings.yaml` is filled from `reports/psi.json`.

## Stage 4 — Ops monitoring and handoff

Aryan independently verified all six PSI values from the original DVC-matching
files. Repeated count-feature quantiles now fall back to exactly ten bins;
`nearby_pumps` PSI is **0.1527** and `temp_c` remains most drifted (**3.5073**).
`reports/ops-stage4-drift.json` contains the reference edges, counts and hashes.

```bash
PYTHONPATH=src python -m mp299_ops.monitoring  # original local CSVs required
PYTHONPATH=src python -m mp299_ops.final_check --with-data
```

The read-only final checker verifies drift evidence, registry/artifact agreement,
zone MAE, the 15% promotion rule and holdout output. **Exit 2 means pending team
work.** At the time of Aryan's handoff, Sakshi's v2, evaluation/decision fields
and holdout CSV were pending; they are now complete (see the Model Lead
section below). No model was retrained or promoted by this Ops contribution. See [Stage 4 commands, measured
handoff values and responsibilities](docs/ops-stage4.md).

Prepared with AI assistance.

## Stage 4 — Model Lead completion (29 November 2026)

V2 is now `mp299-fuel-sales@champion`. On the same last 90 date-sorted later
rows, MAE decreased from **4180.815077** (v1) to **2850.265102 L/day** (v2):
**31.8251% improvement**, meeting the 15% promotion rule. The worst-served
v1 zone is **Industrial**, with MAE **8987.680732 L/day** on all later rows.

V2 is Ridge (`alpha=0.1`), selected entirely within update data and refitted
on the 1,000 repaired training rows plus the first 210 later rows. All final
90 check rows remain outside fitting and selection. V1, its run and its
original summary are preserved. `models/model.joblib` now contains v2.

All **250 holdout predictions** are committed to
`predictions/holdout_predictions.csv`, with exactly `record_id,prediction`.
`reports/findings.yaml` is complete; the independent Ops readiness check
passes with no pending outputs. See [the Stage 4 model report](docs/model-stage4.md)
for scores, split evidence, registry IDs and reproduction commands.

```powershell
$env:PYTHONPATH="src"
python -m pytest -q
python -m mp299_ops.final_check
python -m mp299.service_smoke
```

CI requires the completed Stage 4 gate, rebuilds the image and smoke-tests the
selected champion. Course submission still requires each member's own form.

## Final status — 29 November 2026

| Stage | Owner | Status |
|---|---|---|
| 1 — data problems, `findings.yaml` data issues | Data Lead (Yash) | done |
| 2 — cleaning code, tests; MLflow v1 champion | Yash / Sakshi | done |
| 3 — data contract validation; API + logging + container CI | Yash / Aryan / Sakshi | done |
| 4 — PSI drift; monitoring and Ops checks; v2 retraining, promotion, holdout | Yash / Aryan / Sakshi | done |

Each member must still submit the course form separately with this repository link.

## Layout

```
params.yaml              settings read by src/mp299/config.py
src/mp299/               config, data_checks, cleaning, validation, drift,
                         train, retrain, champion, service_smoke
src/mp299_ops/           deployment, prediction_logging, monitoring, final_check
app/main.py              FastAPI prediction service
tests/                   pytest tests (no CSVs needed)
models/                  model_v1.joblib, model_v2.joblib, model.joblib (service)
predictions/             holdout_predictions.csv (250 rows)
reports/findings.yaml    the marking form
reports/psi.json         PSI per numeric feature
docs/                    model and Ops notes per stage
k8s/, Dockerfile         deployment manifests and image
```
