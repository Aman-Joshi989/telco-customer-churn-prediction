"""Bootstrap CI for the net-value difference between the chosen threshold (0.56)
and the 0.5 default, on the held-out test set.

Run:  python threshold_bootstrap.py --data <telco.csv> --model artifacts/model.joblib
"""
import sys, argparse
from pathlib import Path
import numpy as np, pandas as pd, joblib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.model_selection import train_test_split
from train import load, RANDOM_STATE, OFFER_COST, CUSTOMER_LTV, SAVE_RATE

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model", default="artifacts/model.joblib")
ap.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()

X, y = load(a.data)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=RANDOM_STATE)
model = joblib.load(a.model)
proba = model.predict_proba(X_te)[:, 1]
yt = y_te.values

def nv(y_true, p, t):
    pred = (p >= t).astype(int)
    tp = ((pred == 1) & (y_true == 1)).sum()
    fp = ((pred == 1) & (y_true == 0)).sum()
    return tp * SAVE_RATE * CUSTOMER_LTV - (tp + fp) * OFFER_COST

print(f"point: thr0.56 ={nv(yt,proba,0.56):,.0f}  thr0.50 ={nv(yt,proba,0.50):,.0f}  diff={nv(yt,proba,0.56)-nv(yt,proba,0.50):,.0f}")

rng = np.random.default_rng(42)
n = len(yt); diffs = np.empty(a.n_boot)
for i in range(a.n_boot):
    idx = rng.integers(0, n, n)
    yb, pb = yt[idx], proba[idx]
    diffs[i] = nv(yb, pb, 0.56) - nv(yb, pb, 0.50)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"bootstrap mean diff = {diffs.mean():,.0f}")
print(f"95% CI = [{lo:,.0f}, {hi:,.0f}]")
print(f"P(threshold better) = {(diffs>0).mean():.3f}")
