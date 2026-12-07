# Customer Churn Prediction — IBM Telco

Predicting which telecom customers will churn, and choosing who to spend retention budget on.

**Headline result:** tuned XGBoost reaches **PR-AUC 0.663** and **ROC-AUC 0.846** on held-out data,
against a PR-AUC floor of 0.265. At the value-maximising threshold it catches **76% of churners**
at 55% precision.

---

## Data

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) —
7,043 customers, 20 features, 26.5% churn rate.

`TotalCharges` ships as text with 11 blank strings. All 11 are customers with `tenure = 0`, i.e.
never billed, so they are filled with 0 rather than the column median — the median would invent a
billing history for customers who have none.

## Why not accuracy

A classifier that predicts "nobody churns" scores **73.5% accuracy** and catches **zero** churners.
Accuracy is not a useful objective on a 26.5% positive class, so everything here is scored on
PR-AUC, whose floor is the churn rate (0.265).

## Which features matter

Chi-square tests with Cramér's V as the effect size:

| Feature | χ² | Cramér's V |
|---|---|---|
| Contract | 1184.6 | 0.410 |
| OnlineSecurity | 850.0 | 0.347 |
| TechSupport | 828.2 | 0.343 |
| InternetService | 732.3 | 0.322 |
| PaymentMethod | 648.1 | 0.303 |
| … | | |
| PhoneService | 0.9 | 0.011 (not significant, p = 0.339) |
| gender | 0.5 | 0.008 (not significant, p = 0.487) |

Contract type dominates. Month-to-month customers churn at **42.7%**, one-year at 11.3%, two-year
at **2.8%**. Gender and PhoneService are not associated with churn at all — worth stating, because
reporting what *doesn't* predict is as useful as reporting what does.

## Models

Stratified 5-fold cross-validation, scored on average precision:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| **Logistic Regression** | 0.8459 ± 0.0124 | **0.6600** ± 0.0196 |
| LightGBM | 0.8383 ± 0.0080 | 0.6497 ± 0.0215 |
| XGBoost | 0.8251 ± 0.0078 | 0.6279 ± 0.0202 |
| Random Forest | 0.8248 ± 0.0110 | 0.6113 ± 0.0325 |

**Logistic regression beat all three tree ensembles out of the box** (0.6600). Tuning XGBoost over
30 candidates lifted it to 0.6709 — ahead, but by 0.011, which is well inside the ±0.02 fold
standard deviation.

**The deployed model is the tuned XGBoost.** That is a defensible but marginal call, and worth
being honest about: on this dataset logistic regression is within noise of it, trains in a
fraction of the time and is far easier to explain. If inference cost or interpretability mattered
more than a hundredth of PR-AUC, logistic regression would be the better production choice. The
serving pipeline is model-agnostic — swapping it is a one-line change in `train.py`.

## Choosing the threshold

0.5 is a default, not a decision. **The threshold is selected from out-of-fold predictions on the
training set and frozen before the test set is touched once.** Choosing it on test outcomes and
then reporting the financial value of those same customers would be optimistically biased. With a £50 retention offer, £500 customer LTV and an assumed 30%
save rate, net value is maximised at **threshold 0.56**:

| | |
|---|---|
| Customers contacted | 516 |
| Churners caught | 283 of 374 |
| Precision | 0.548 |
| Recall | 0.757 |
| Net value | £16,650 |

On the held-out test set the frozen threshold returns **£16,650** against **£16,350** at the 0.5
default. Bootstrapping that difference over 10,000 resamples of the test set gives:

| | |
|---|---|
| Mean difference | +£299 |
| 95% CI | **[−£800, +£1,350]** |
| P(tuned beats 0.5) | 0.70 |

**The gain is not distinguishable from noise and is not claimed as an uplift.** The net-value curve
is flat near its optimum, so the value of this analysis is in choosing the threshold deliberately
and knowing the economics — not in the £300.

Reproduce with:

```bash
python serving/threshold_bootstrap.py --data <telco.csv> --model artifacts/model.joblib
```

A three-way split run (60/20/20, threshold picked on a separate validation set) landed on 0.57 and
scored *below* the 0.5 default on test, which is the same conclusion arrived at another way.

## Held-out performance at threshold 0.56

| Metric | Value |
|---|---|
| ROC-AUC | 0.8457 |
| PR-AUC | 0.6626 |
| Precision | 0.5484 |
| Recall | 0.7567 |
| F1 | 0.6360 |
| Brier score | 0.1620 |

Calibration is checked explicitly — the threshold economics above are only valid if a predicted
0.7 corresponds to roughly 70% observed churn.

## Top predictors

`Contract_Month-to-month` (0.443 importance, far ahead of everything else), `OnlineSecurity_No`,
`InternetService_Fiber optic`, `TechSupport_No`.

The story is coherent: customers on rolling contracts, without support add-ons, on fiber.

## What this supports

Rank customers by churn probability and contact the top segment. At 55% precision, roughly one in
two contacted customers is a genuine churn risk — workable for a £50 offer, not workable if the
intervention were expensive.

## Limitations

1. A static snapshot with no time dimension. There is no way to validate on a future period, so
   this cannot be called a forecast the way a time-split model can.
2. The 30% save rate is assumed, not measured. Net-value figures move linearly with it and should
   be treated as illustrative until a holdout test measures the real rate.
3. 7,043 rows from one telecom. Nothing here shows the drivers generalise.
4. No causal claim. Month-to-month contracts predict churn; moving a customer onto an annual
   contract would not necessarily prevent it.

## Reproducing

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn scipy
# download the CSV from the Kaggle link above, place it beside the notebook
jupyter notebook telco_churn_prediction.ipynb
```

Seed fixed at 42.

---

## Serving

The model is wrapped in a FastAPI service with MLflow tracking and a Docker setup — see
[`serving/DEPLOYMENT.md`](serving/DEPLOYMENT.md).

The operating threshold (0.56, chosen on retention economics) is written to
`artifacts/metadata.json` at training time and read by the API at startup, so the deployed
decision matches the analysis rather than silently reverting to 0.5.

```bash
cd serving
python train.py --data ../WA_Fn-UseC_-Telco-Customer-Churn.csv --out artifacts
uvicorn app.main:app --port 8000
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness and active threshold |
| GET | `/metadata` | training metrics and MLflow run id |
| POST | `/predict` | score one customer |
| POST | `/predict/batch` | score up to 1,000 |

A new fiber customer on a month-to-month contract scores **0.937**; an equivalent customer at 68
months on a two-year contract scores **0.042**. Seven tests cover the endpoints, input validation
and that ordering.

---

## Explainability (SHAP)

![SHAP summary](docs/shap_summary.png)

Mean |SHAP| across the held-out set, top 5:

| Feature | mean \|SHAP\| |
|---|---|
| Contract: month-to-month | 0.646 |
| tenure | 0.399 |
| OnlineSecurity: No | 0.257 |
| MonthlyCharges | 0.215 |
| InternetService: Fiber optic | 0.214 |

**SHAP and gain-based importance disagree, and it matters.** XGBoost's built-in importance ranks
`tenure` eleventh; SHAP ranks it second. Gain measures how often a feature is split on and how much
it reduces loss at those splits — it is biased toward high-cardinality continuous features in some
settings and against them in others. SHAP measures each feature's actual contribution to each
prediction. The SHAP ordering is the one to quote, and tenure being second is substantively right:
how long someone has been a customer is the second-strongest churn signal after contract type.

A waterfall for the highest-risk customer in the test set (p = 0.963) is in
[`docs/shap_waterfall_highest_risk.png`](docs/shap_waterfall_highest_risk.png) — tenure contributes
+0.84 and month-to-month contract +0.55 to the log-odds.

## Drift monitoring

The service tracks incoming scoring traffic against a reference profile captured at training time
(`artifacts/drift_reference.json`).

- **Numeric features** — two-sample Kolmogorov–Smirnov, alerting at p < 0.01
- **Categorical features** — population stability index, warn at 0.10, alert at 0.25
- **Prediction drift** — KS on the score distribution itself, which usually moves first

`GET /monitoring/drift` returns per-feature statistics over a rolling 500-request window.

Verified end to end: sending 150 high-risk customers to a running instance moved the mean predicted
probability from a reference 0.406 to 0.937 and raised alerts on tenure (KS = 0.908), MonthlyCharges
(KS = 0.824) and 18 other features.

Thresholds of 0.10 and 0.25 for PSI are the conventional starting points, not laws. They should be
tuned against observed traffic before anyone is paged.

## Validating the save-rate assumption

The threshold economics assume a 30% save rate. [`experiment/`](experiment/) designs the A/B test
that would measure it: power analysis with the MDE set at break-even (10pp), 950 customers per
arm, stratified randomisation, a quantified peeking penalty, and a decision rule tied to the
confidence interval rather than to p < 0.05.

The worked analysis is deliberately a case where the test is significant (p = 0.0045) and the
campaign still loses money, because the CI lower bound does not clear break-even.

## Model card, monitoring and retraining

[`serving/MODEL_CARD.md`](serving/MODEL_CARD.md) documents intended use, limitations, the monitoring
signals and thresholds, and the retraining policy — scheduled quarterly, with drift, calibration,
performance and upstream-change triggers, plus the promotion and rollback procedure.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the 13 tests on every push, then builds
the Docker image, starts the container, waits for the healthcheck and scores a customer through it.
