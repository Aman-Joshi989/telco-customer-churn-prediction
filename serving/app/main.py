"""Churn scoring service.

Serves the model trained by train.py. The operating threshold is read from the
training metadata rather than hardcoded to 0.5, so the deployed decision matches
the one chosen on retention economics.
"""
import json, logging, os, time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .monitoring import DriftMonitor
from .schemas import Customer, Prediction, BatchRequest, BatchResponse

ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn-api")
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_path, meta_path = ARTIFACTS / "model.joblib", ARTIFACTS / "metadata.json"
    if not model_path.exists():
        raise RuntimeError(f"No model at {model_path}. Run train.py first.")
    state["model"] = joblib.load(model_path)
    state["meta"] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    state["threshold"] = float(state["meta"].get("threshold", 0.5))
    state["monitor"] = DriftMonitor(ARTIFACTS / "drift_reference.json")
    log.info("model loaded, threshold=%.2f", state["threshold"])
    yield
    state.clear()


app = FastAPI(
    title="Telco Churn Scoring API",
    description="Scores customers for churn risk. Threshold chosen on retention economics.",
    version="1.0.0",
    lifespan=lifespan,
)


def _band(p: float) -> str:
    return "high" if p >= 0.66 else "medium" if p >= 0.33 else "low"


def _score(rows: list[dict]) -> list[Prediction]:
    df = pd.DataFrame(rows)
    proba = state["model"].predict_proba(df)[:, 1]
    t = state["threshold"]
    monitor = state.get("monitor")
    if monitor is not None:
        monitor.record(rows, [float(p) for p in proba])
    return [Prediction(churn_probability=round(float(p), 4), churn=bool(p >= t),
                       threshold=t, risk_band=_band(float(p))) for p in proba]


@app.middleware("http")
async def timing(request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Response-Time-ms"] = f"{(time.perf_counter()-t0)*1000:.1f}"
    return resp


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok", "model_loaded": "model" in state,
            "threshold": state.get("threshold")}


@app.get("/metadata", tags=["ops"])
def metadata():
    m = state.get("meta", {})
    return {"threshold": m.get("threshold"), "metrics": m.get("metrics"),
            "run_id": m.get("run_id"), "confusion_matrix": m.get("confusion_matrix")}


@app.get("/monitoring/drift", tags=["ops"])
def drift():
    """Compare recent scoring traffic against the training reference profile."""
    monitor = state.get("monitor")
    if monitor is None:
        return {"status": "disabled"}
    return monitor.report()


@app.post("/predict", response_model=Prediction, tags=["scoring"])
def predict(customer: Customer):
    try:
        return _score([customer.model_dump()])[0]
    except Exception as e:
        log.exception("prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse, tags=["scoring"])
def predict_batch(req: BatchRequest):
    try:
        preds = _score([c.model_dump() for c in req.customers])
        return BatchResponse(predictions=preds, count=len(preds))
    except Exception as e:
        log.exception("batch prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.exception_handler(RuntimeError)
def runtime_handler(_, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})
