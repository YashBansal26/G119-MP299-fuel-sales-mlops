# Stage 4 Model Lead completion — G119 / MP299

Owner: Sakshi (S24CSEU0449). Completed 29 November 2026 (IST).
Implementation and documentation were prepared with AI assistance.

## Outcome

**Promote v2.** On the same final 90 later records, v1 MAE was
**4180.815077 L/day** and v2 MAE was **2850.265102 L/day**, a **31.8251%**
reduction. This exceeds the required 15% reduction. Registry version 2 now
has alias `champion`, and `models/model.joblib` is its verified service artifact.

| v1 evaluation on all 300 later rows | MAE (L/day) |
| --- | ---: |
| City | 1898.925988 |
| Highway | 1817.975584 |
| Industrial | 8987.680732 |

Industrial is the worst-served group. The Ops PSI results are preserved:
`temp_c` is most drifted, with PSI 3.5073; the corrected ten-bin
`nearby_pumps` PSI remains 0.1527.

## Training and selection isolation

The command verifies original CSV SHA256, DVC MD5 and byte counts before
working on copies. The original CSV bytes are unchanged and remain outside Git.

1. Apply the established fixed training repairs without globally imputing
   numeric features. All learned transformations remain inside the pipeline.
2. Stable-sort the 300 later rows by date, preserving source order for ties.
   The first **210** are update rows; the last **90** are the final check set.
3. Compare the six existing settings using only development data: the original
   1,000 repaired training rows plus the first **147** update rows for fitting,
   and the remaining **63 update rows** for model selection.
4. Select **Ridge, alpha=0.1** by the internal validation MAE. Refit its entire
   pipeline, including imputation/scaling/encoding, on all **1,210 allowed rows**.
5. Compare the fitted v2 and immutable v1 once on the same final 90 check rows.
   Those rows are excluded from both model fitting and hyperparameter selection.
6. Apply `MAE_v2 <= 0.85 * MAE_v1`, promote v2, and predict all **250** holdout
   rows with the selected registry champion, preserving source record order.

| Development setting | Internal validation MAE |
| --- | ---: |
| Ridge, alpha 0.1 | 2205.562 |
| Ridge, alpha 1 | 2208.780 |
| Ridge, alpha 10 | 2240.557 |
| Random forest, 100 trees, depth 8 | 2549.139 |
| Random forest, 200 trees, depth 12 | 2414.819 |
| Gradient boosting, 100 trees, depth 2 | 2239.261 |

This internal score selected the setting; it is separate from final check MAE.
Training/check IDs, ordered partition hashes and fitted preprocessing statistics
are saved in the final run's artifacts and `reports/retraining_results.json`.
The partition hashes agree with the independent Ops handoff.

## Registry and outputs

| Item | Value |
| --- | --- |
| Experiment | `G119-MP299-fuel-sales` |
| Registered model | `mp299-fuel-sales` |
| Preserved v1 run | `a27d339a2edd44a4b2ccb441cec32afb` |
| New v2 run / selected champion | `731d4087a58c4125a7a91257e3a3c98f` |
| Historical v1 file | `models/model_v1.joblib` |
| Retrained v2 file | `models/model_v2.joblib` |
| Service model | `models/model.joblib` (identical bytes to v2) |
| Final output | `predictions/holdout_predictions.csv` |

The CSV has exactly `record_id,prediction`, 250 finite predictions and every
holdout ID in source order. Every value is checked against the registry champion.
The holdout has no target labels, so no holdout MAE is claimed.

The database retains all six Stage 2 runs and adds six internal-selection runs
plus the final v2 run. Every run has the original training `data_sha256` and an
MAE metric. V2 also records the later-data hash and exact split evidence.
The original Stage 2 summary and v1 registered run are preserved; the findings
`best_run_id` remains the documented v1 run, while `champion_version` becomes 2.

Local experiment/run artifact paths were normalized to repository-relative
locations without changing run IDs or scores. Both versions and tracking
artifacts can be loaded after copying the repository to another directory.

## Verification and commands

The independent Ops gate passed with original data recomputation and no pending
items. Tests cover the split boundary, training-only preprocessing, promotion
threshold, preserved v1, saved v2 evidence, repeat-run protection, registry
relocation, service output, logging and existing data/deployment contracts.
CI now requires the final consistency gate to pass; it no longer allows pending
model outputs. It then rebuilds the container and compares its HTTP prediction
against the selected champion.

The combined local suite passed **73 tests**. The selected-model TestClient
acceptance check returned **16379.21924062445 L/day**, identical to the service
artifact and registry v2. The real local HTTP check is recorded separately in
`reports/stage4_model_smoke_http.json`.

From the repository root with pinned requirements installed:

```powershell
$env:PYTHONPATH="src"
python -m pytest -q
python -m mp299_ops.final_check
python -m mp299.service_smoke
```

With unchanged original CSVs restored, independently recompute all scores:

```powershell
python -m mp299_ops.final_check --with-data
```

The reproducible training command is `python -m mp299.retrain` on a fresh
Stage 3 checkout with original CSVs. An already completed checkout refuses to
create a third model version, preserving the submitted evidence.

Historical Stage 3 reports describe v1 at that time. The current smoke command
supports the selected v1 or v2 while still checking historical v1 provenance.
`reports/stage4_model_smoke.json` records the selected-v2 API acceptance check.

The Model Lead code and artifacts are complete. Every team member must still
submit the course form separately with the same public repository link.
