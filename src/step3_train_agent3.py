"""Train the Agent 3 signal combiner (Balanced Logistic Regression).

Uses the same protocol as src/eval_metric_logreg.py so the saved model is the
one evaluated in the report:
  * chronological 70% train / 15% validation / 15% test split by date
  * fixed hyper-parameters (C = 1.0, class_weight = "balanced"), no tuning on test data
  * features: Agent 1 `prob_up` and Agent 2 daily `sentiment_score`
  * `a1_split` (if present) records whether Agent 1 saw the row in its train/val/test window;
    all Agent 3 validation and test rows are Agent 1 out-of-sample.

The fitted model is saved to models/agent3/combiner_lr.pkl (plain pickle, as read by
src/app.py) and the validation/test metrics to models/agent3/metrics.json.
"""
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

ALIGNED_CSV = "data/aligned_agent_outputs.csv"
MODEL_OUT = "models/agent3/combiner_lr.pkl"
METRICS_OUT = "models/agent3/metrics.json"
FEATURES = ["prob_up", "sentiment_score"]
C = 1.0
CLASS_WEIGHT = "balanced"
THRESHOLD = 0.50


def eval_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float = THRESHOLD) -> dict:
    preds = (probs >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "auc": auc,
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "down_recall": float(recall_score(y_true, preds, pos_label=0, zero_division=0)),
        "up_recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "pred_up_rate": float(preds.mean()),
        "true_up_rate": float(y_true.mean()),
    }


def main() -> None:
    df = pd.read_csv(ALIGNED_CSV)
    if "date" in df.columns:
        df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=FEATURES + ["target_up"]).reset_index(drop=True)
    if len(df) < 10:
        raise RuntimeError(f"Only {len(df)} aligned rows found; need at least 10.")

    y = (df["target_up"].to_numpy(dtype=float) > 0).astype(int)
    X = df[FEATURES].to_numpy(dtype=float)

    n = len(df)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    X_train, y_train = X[:i1], y[:i1]
    X_val, y_val = X[i1:i2], y[i1:i2]
    X_test, y_test = X[i2:], y[i2:]
    print(f"Aligned rows: {n} | train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

    # Leakage diagnostic: in which Agent 1 window (train/val/test) does each row fall?
    a1_windows = None
    if "a1_split" in df.columns:
        a1_windows = {
            name: df["a1_split"].iloc[sl].value_counts().to_dict()
            for name, sl in (("agent3_train", slice(0, i1)), ("agent3_val", slice(i1, i2)), ("agent3_test", slice(i2, n)))
        }
        for name, counts in a1_windows.items():
            print(f"  {name}: Agent 1 window counts = {counts}")

    clf = LogisticRegression(C=C, class_weight=CLASS_WEIGHT, max_iter=1000)
    clf.fit(X_train, y_train)

    metrics = {
        "split": "chronological 70/15/15",
        "C": C,
        "class_weight": CLASS_WEIGHT,
        "threshold": THRESHOLD,
        "coef_agent1": float(clf.coef_[0][0]),
        "coef_agent2": float(clf.coef_[0][1]),
        "intercept": float(clf.intercept_[0]),
        "validation": eval_predictions(y_val, clf.predict_proba(X_val)[:, 1]),
        "test": eval_predictions(y_test, clf.predict_proba(X_test)[:, 1]),
        "agent1_only_test": eval_predictions(y_test, X_test[:, 0]),
        "agent1_window_counts": a1_windows,
    }

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(clf, f)
    with open(METRICS_OUT, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"w_prob_up={metrics['coef_agent1']:.6f}, w_sentiment={metrics['coef_agent2']:.6f}, "
          f"intercept={metrics['intercept']:.6f}")
    for name in ("validation", "test"):
        m = metrics[name]
        print(f"{name:10s} n={m['n']} acc={m['accuracy']:.4f} auc={m['auc']:.4f} macro_f1={m['macro_f1']:.4f}")
    print(f"Saved model -> {MODEL_OUT} | metrics -> {METRICS_OUT}")


if __name__ == "__main__":
    main()
