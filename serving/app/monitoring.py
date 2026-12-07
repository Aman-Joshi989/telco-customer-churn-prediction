"""Drift monitoring for the churn service.

Records a reference profile at training time, then compares live scoring traffic
against it. Numeric features use the two-sample Kolmogorov-Smirnov statistic;
categorical features use population stability index (PSI). Prediction drift is
tracked on the score distribution itself, which often moves before the inputs
visibly do.
"""
from __future__ import annotations

import json, logging, threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np, pandas as pd
from scipy import stats

log = logging.getLogger("churn-api.monitoring")

# thresholds are conventional starting points, not laws - tune them on your own traffic
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_ALERT_P = 0.01


def population_stability_index(ref: pd.Series, cur: pd.Series) -> float:
    """PSI over the union of observed categories, with Laplace smoothing."""
    cats = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique()))
    r = np.array([(ref == c).sum() for c in cats], dtype=float) + 0.5
    c = np.array([(cur == c).sum() for c in cats], dtype=float) + 0.5
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def build_reference(X: pd.DataFrame, proba: np.ndarray) -> dict[str, Any]:
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return {
        "n": int(len(X)),
        "numeric": {c: X[c].dropna().tolist() for c in num},
        "categorical": {c: X[c].astype(str).tolist() for c in cat},
        "prediction": np.asarray(proba).tolist(),
    }


class DriftMonitor:
    """Thread-safe ring buffer of recent requests, compared against a reference profile."""

    def __init__(self, reference_path: str | Path, window: int = 500, min_samples: int = 50):
        self.path = Path(reference_path)
        self.window, self.min_samples = window, min_samples
        self._lock = threading.Lock()
        self._rows: deque[dict] = deque(maxlen=window)
        self._scores: deque[float] = deque(maxlen=window)
        self.reference: dict | None = None
        if self.path.exists():
            self.reference = json.loads(self.path.read_text())
            log.info("drift reference loaded (n=%s)", self.reference.get("n"))
        else:
            log.warning("no drift reference at %s; monitoring disabled", self.path)

    def record(self, rows: list[dict], scores: list[float]) -> None:
        with self._lock:
            self._rows.extend(rows)
            self._scores.extend(float(s) for s in scores)

    @property
    def observed(self) -> int:
        return len(self._rows)

    def report(self) -> dict[str, Any]:
        if self.reference is None:
            return {"status": "disabled", "reason": "no reference profile"}
        with self._lock:
            rows, scores = list(self._rows), list(self._scores)
        if len(rows) < self.min_samples:
            return {"status": "warming_up", "observed": len(rows),
                    "min_samples": self.min_samples}

        cur = pd.DataFrame(rows)
        features: dict[str, Any] = {}
        alerts: list[str] = []

        for c, ref_vals in self.reference["numeric"].items():
            if c not in cur:
                continue
            ks, p = stats.ks_2samp(np.asarray(ref_vals, dtype=float),
                                   pd.to_numeric(cur[c], errors="coerce").dropna().values)
            drifted = bool(p < KS_ALERT_P)
            features[c] = {"test": "ks", "statistic": round(float(ks), 4),
                           "p_value": float(p), "drifted": drifted}
            if drifted:
                alerts.append(f"{c}: KS={ks:.3f}, p={p:.2e}")

        for c, ref_vals in self.reference["categorical"].items():
            if c not in cur:
                continue
            psi = population_stability_index(pd.Series(ref_vals), cur[c].astype(str))
            level = "alert" if psi >= PSI_ALERT else "warn" if psi >= PSI_WARN else "ok"
            features[c] = {"test": "psi", "psi": round(psi, 4), "level": level,
                           "drifted": level == "alert"}
            if level == "alert":
                alerts.append(f"{c}: PSI={psi:.3f}")

        ks_p, p_p = stats.ks_2samp(np.asarray(self.reference["prediction"], dtype=float),
                                   np.asarray(scores, dtype=float))
        pred = {"test": "ks", "statistic": round(float(ks_p), 4), "p_value": float(p_p),
                "drifted": bool(p_p < KS_ALERT_P),
                "reference_mean": round(float(np.mean(self.reference["prediction"])), 4),
                "current_mean": round(float(np.mean(scores)), 4)}
        if pred["drifted"]:
            alerts.append(f"prediction distribution: KS={ks_p:.3f}, p={p_p:.2e}")

        return {"status": "alert" if alerts else "ok",
                "observed": len(rows), "window": self.window,
                "features": features, "prediction_drift": pred, "alerts": alerts}
