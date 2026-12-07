# Model Card — Telco Churn Classifier

## Overview

| | |
|---|---|
| Task | Binary classification: will a customer churn? |
| Model | XGBoost classifier inside a scikit-learn Pipeline (StandardScaler + OneHotEncoder) |
| Version | trained from `train.py`, run id recorded in `artifacts/metadata.json` |
| Training data | IBM Telco Customer Churn, 7,043 customers, 26.5% positive |
| Intended use | ranking customers by churn risk to prioritise a retention offer |
| Out of scope | individual-level decisions without human review; pricing; any use outside this dataset's population |

## Performance (held-out test set, n = 1,409)

| Metric | Value |
|---|---|
| ROC-AUC | 0.846 |
| PR-AUC | 0.663 (floor 0.265) |
| Precision @ threshold 0.56 | 0.548 |
| Recall @ threshold 0.56 | 0.757 |
| F1 | 0.636 |
| Brier score | 0.162 |

The operating threshold is chosen from out-of-fold predictions on the training set and frozen
before the test set is used once. Its net-value advantage over the 0.5 default is +£299, 95%
bootstrap CI [−£800, +£1,350] — **not statistically distinguishable from the default.**

## Known limitations

1. **Static snapshot.** No time dimension, so this cannot be validated as a forecast.
2. **The 30% save rate is assumed, not measured.** See `../experiment/` for the test that would
   measure it. All net-value figures move linearly with it.
3. **One telecom, 7,043 rows.** No evidence the drivers generalise.
4. **Association, not causation.** Month-to-month contracts predict churn; moving a customer onto
   an annual contract would not necessarily prevent it.
5. **No fairness audit.** Gender is not predictive here (χ² p = 0.49), but no formal subgroup
   performance analysis has been run. Do not deploy against protected groups without one.

## Monitoring in production

`GET /monitoring/drift` compares a rolling 500-request window against the training reference
profile stored at `artifacts/drift_reference.json`.

| Signal | Test | Warn | Alert |
|---|---|---|---|
| Numeric features | two-sample Kolmogorov–Smirnov | — | p < 0.01 |
| Categorical features | population stability index | PSI ≥ 0.10 | PSI ≥ 0.25 |
| Predicted score distribution | Kolmogorov–Smirnov vs reference scores | — | p < 0.01 |

Prediction drift usually moves before input drift is visible, so the score distribution is the
first thing to watch.

**Thresholds of 0.10 and 0.25 are conventional starting points, not laws.** They should be
re-tuned against observed traffic before anyone is paged, or the service will cry wolf.

## Retraining policy

**Scheduled.** Retrain quarterly. Telco churn drivers move with contract and pricing changes
rather than weekly, so a shorter cadence mostly refits noise.

**Triggered.** Retrain ahead of schedule on any of:

| Trigger | Condition |
|---|---|
| Input drift | PSI ≥ 0.25 on any feature with importance ≥ 0.05, sustained over two consecutive windows |
| Prediction drift | KS p < 0.01 on the score distribution, sustained over two windows |
| Calibration decay | Brier score on labelled outcomes exceeds 0.20 (baseline 0.162) |
| Performance decay | PR-AUC on labelled outcomes falls below 0.60 (baseline 0.663) |
| Upstream change | any schema change, new category value, or billing-system migration |

"Sustained over two windows" matters: a single window can trip on a marketing campaign that
sends unusual traffic for an afternoon.

**Procedure.**

1. Retrain with `train.py`, which logs the run to MLflow and writes a fresh threshold.
2. Compare the candidate against the incumbent on the same held-out split. Promote only if PR-AUC
   is not worse by more than one standard deviation of the fold scores (±0.02).
3. Re-derive the operating threshold out-of-fold. Never carry the old threshold across.
4. Regenerate `drift_reference.json`, or the new model is monitored against a stale baseline.
5. Shadow the candidate for one window before switching traffic.
6. Keep the previous `model.joblib` and its metadata for rollback.

**Labels arrive late.** Churn is only observable after the fact, so performance-based triggers
operate on a lag of one observation period. Drift triggers are the early warning; performance
triggers are confirmation.

## Reproducing

```bash
python train.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv --out artifacts
pytest tests/ -q
```

Seed fixed at 42. The MLflow run id for the current artifact is in `artifacts/metadata.json`.
