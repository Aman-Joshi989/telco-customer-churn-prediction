"""Train the churn model, log the run to MLflow, and persist the fitted pipeline."""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np, pandas as pd, joblib, mlflow, mlflow.sklearn
from app.monitoring import build_reference
from sklearn.model_selection import (StratifiedKFold, RandomizedSearchCV,
                                     train_test_split, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
                             recall_score, f1_score, brier_score_loss, confusion_matrix)
import xgboost as xgb

RANDOM_STATE = 42
TARGET = "Churn"
DROP = ["customerID"]

# retention economics used to pick the operating threshold
OFFER_COST, CUSTOMER_LTV, SAVE_RATE = 50.0, 500.0, 0.30


def load(path: str):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df = df.drop(columns=[c for c in DROP if c in df.columns])
    y = (df.pop(TARGET) == "Yes").astype(int)
    return df, y


def build_pipeline(X, pos_weight):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat),
    ])
    clf = xgb.XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss",
                            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    return Pipeline([("pre", pre), ("clf", clf)]), num, cat


def pick_threshold(y_true, proba):
    """Choose the threshold that maximises net retention value, not 0.5."""
    best_t, best_v = 0.5, -np.inf
    for t in np.arange(0.05, 0.95, 0.01):
        pred = (proba >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        v = tp * SAVE_RATE * CUSTOMER_LTV - (tp + fp) * OFFER_COST
        if v > best_v:
            best_t, best_v = float(t), float(v)
    return round(best_t, 2), round(best_v, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--n-iter", type=int, default=30)
    ap.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment("telco-churn")

    X, y = load(a.data)
    # Standard 80/20 split. The threshold is chosen from OUT-OF-FOLD predictions on
    # the training set, never from the test set: selecting a threshold on test and
    # then reporting its value on the same rows is optimistically biased.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=RANDOM_STATE)
    print(f"train {len(X_tr):,}  test {len(X_te):,}")
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    pipe, num, cat = build_pipeline(X_tr, pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    grid = {
        "clf__n_estimators": [200, 400, 600],
        "clf__max_depth": [3, 4, 5, 6],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
        "clf__min_child_weight": [1, 3, 5],
    }

    with mlflow.start_run(run_name="xgboost-tuned") as run:
        search = RandomizedSearchCV(pipe, grid, n_iter=a.n_iter, cv=cv,
                                    scoring="average_precision",
                                    random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(X_tr, y_tr)
        model = search.best_estimator_

        # 1. choose the threshold from out-of-fold predictions on the TRAINING set
        proba_oof = cross_val_predict(model, X_tr, y_tr, cv=cv,
                                      method="predict_proba", n_jobs=-1)[:, 1]
        thr, net_value_oof = pick_threshold(y_tr.values, proba_oof)
        print(f"threshold {thr:.2f} chosen on out-of-fold training predictions")

        # 2. freeze it, then evaluate once on the untouched test set
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= thr).astype(int)
        tp_t = int(((pred == 1) & (y_te == 1)).sum())
        fp_t = int(((pred == 1) & (y_te == 0)).sum())
        net_value_test = tp_t * SAVE_RATE * CUSTOMER_LTV - (tp_t + fp_t) * OFFER_COST
        # what the lazy default would have produced on the same test set
        pred_05 = (proba >= 0.5).astype(int)
        tp5 = int(((pred_05 == 1) & (y_te == 1)).sum())
        fp5 = int(((pred_05 == 1) & (y_te == 0)).sum())
        net_value_05 = tp5 * SAVE_RATE * CUSTOMER_LTV - (tp5 + fp5) * OFFER_COST

        metrics = {
            "cv_pr_auc":   float(search.best_score_),
            "oof_pr_auc":  float(average_precision_score(y_tr, proba_oof)),
            "test_roc_auc": float(roc_auc_score(y_te, proba)),
            "test_pr_auc":  float(average_precision_score(y_te, proba)),
            "test_precision": float(precision_score(y_te, pred)),
            "test_recall":    float(recall_score(y_te, pred)),
            "test_f1":        float(f1_score(y_te, pred)),
            "test_brier":     float(brier_score_loss(y_te, proba)),
            "threshold":           thr,
            "net_value_oof_train": net_value_oof,
            "net_value_test":       float(net_value_test),
            "net_value_test_at_0.5": float(net_value_05),
        }
        mlflow.log_params({k.replace("clf__", ""): v for k, v in search.best_params_.items()})
        mlflow.log_params({"n_iter": a.n_iter, "scale_pos_weight": round(pos_weight, 4),
                           "offer_cost": OFFER_COST, "customer_ltv": CUSTOMER_LTV,
                           "save_rate": SAVE_RATE})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model, name="model",
            skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"],
        )

        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        meta = {"threshold": thr,
                "threshold_selected_on": "out-of-fold predictions on the training set; frozen before test evaluation",
                "metrics": metrics, "run_id": run.info.run_id,
                "numeric_features": num, "categorical_features": cat,
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}
        reference = build_reference(X_te, proba)
        (out / "drift_reference.json").write_text(json.dumps(reference))
        joblib.dump(model, out / "model.joblib")
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
        mlflow.log_artifact(str(out / "metadata.json"))
        mlflow.log_artifact(str(out / "drift_reference.json"))

        for k, v in metrics.items():
            print(f"{k:>15}: {v:.4f}" if isinstance(v, float) else f"{k:>15}: {v}")
        print(f"\nrun_id: {run.info.run_id}")
        print(f"saved:  {out/'model.joblib'}")


if __name__ == "__main__":
    main()
