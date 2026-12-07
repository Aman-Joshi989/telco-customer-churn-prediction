# Serving the churn model

A FastAPI service that scores customers for churn risk, with MLflow tracking the training runs
and Docker for deployment.

## What is here

```
train.py              train, log to MLflow, persist the fitted pipeline
app/schemas.py        Pydantic request/response models (strict field validation)
app/main.py           FastAPI service
tests/test_api.py     7 tests, including a behavioural one
Dockerfile            python:3.12-slim, non-root user, healthcheck
docker-compose.yml    api + MLflow tracking server
```

## Design notes

**The threshold is not 0.5.** `train.py` picks the operating threshold by maximising net retention
value (£50 offer, £500 LTV, 30% save rate) and writes it to `artifacts/metadata.json`. The service
reads it at startup. A deployed model that silently reverts to 0.5 throws away the entire
threshold analysis.

**The whole pipeline is serialised, not just the classifier.** `model.joblib` contains the
`ColumnTransformer` as well, so the API accepts raw customer fields and does its own scaling and
encoding. There is no preprocessing code duplicated between training and serving, which is where
training/serving skew usually comes from.

**Validation is strict.** `Contract: "Three year"` returns 422, not a silent miscategorisation.
Every categorical field is a `Literal` with the exact training values.

## Running it

```bash
# 1. train (writes artifacts/ and logs to MLflow)
python train.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv --out artifacts

# 2. serve
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 3. or with Docker
docker compose up --build
```

MLflow UI at `http://localhost:5000`, API docs at `http://localhost:8000/docs`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness, model loaded, active threshold |
| GET | `/metadata` | training metrics, run id, confusion matrix |
| POST | `/predict` | score one customer |
| POST | `/predict/batch` | score up to 1,000 |

### Example

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No",
       "tenure":1,"PhoneService":"Yes","MultipleLines":"No",
       "InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No",
       "DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes",
       "StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes",
       "PaymentMethod":"Electronic check","MonthlyCharges":95.0,"TotalCharges":95.0}'
```

```json
{"churn_probability": 0.9374, "churn": true, "threshold": 0.56, "risk_band": "high"}
```

The same request with `tenure: 68`, `Contract: "Two year"` and support add-ons returns
`0.0421` — consistent with contract type being the dominant driver.

## Tests

```bash
pytest tests/ -q
```

Seven tests: health, metadata, response shape, input validation (two cases), batch, and one
behavioural test asserting a month-to-month customer scores above an equivalent two-year
customer. That last one fails if a retrained model ever inverts the dominant relationship,
which a pure schema test would miss.

## MLflow

Each run logs the searched hyperparameters, the retention-economics assumptions, and nine
metrics (CV PR-AUC, held-out ROC-AUC, PR-AUC, precision, recall, F1, Brier, threshold, net
value), plus the model and `metadata.json` as artifacts. Backend is `sqlite:///mlflow.db`;
the file store is deprecated in MLflow 2.19.

## Status

Trained and served successfully; the endpoint responses above are real output from a running
instance. The Docker image is **not yet built or run** — write it up only once you have run
`docker compose up --build` yourself and confirmed the container serves.
