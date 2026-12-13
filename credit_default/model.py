"""Model artifact: train, save, load, score.

The artifact is a calibrated LightGBM plus the decision threshold and the exact feature list, saved with joblib.
joblib files are pickles: only load artifacts you trained yourself or otherwise trust.
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (average_precision_score, brier_score_loss, fbeta_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from . import __version__
from .features import FEATURE_COLUMNS, TARGET, build_features

SEED = 42
ARTIFACT = "credit_default_model.joblib"
METADATA = "metadata.json"

# Hyper-parameters found by tune_model.py (random search, 5-fold CV on the 80% training part, PR-AUC).
PARAMS = dict(n_estimators=500, learning_rate=0.01, num_leaves=31, min_child_samples=20, subsample=0.6,
              subsample_freq=1, colsample_bytree=0.5, reg_lambda=20.0, class_weight="balanced")


def best_f2_threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[int(np.argmax([fbeta_score(y, p >= t, beta=2) for t in grid]))])


def metrics_at(y, p, thr) -> dict:
    pred = p >= thr
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "threshold": float(thr),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)), "f2": float(fbeta_score(y, pred, beta=2)),
            "flag_rate": float(pred.mean()), "base_rate": float(np.mean(y))}


def _calibrated(params: dict) -> CalibratedClassifierCV:
    base = LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, **params)
    return CalibratedClassifierCV(base, method="isotonic", cv=5)


def train(raw: pd.DataFrame, params: dict | None = None) -> tuple[dict, dict]:
    """Return (artifact, metrics). Metrics come from a stratified 20% hold-out the model never saw; the
    shipped artifact is then refit on all rows (so it uses every labelled customer)."""
    params = params or PARAMS
    y = raw[TARGET].astype(int)
    X = build_features(raw)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(_calibrated(params), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    thr = best_f2_threshold(ytr, oof)                      # chosen on training-only out-of-fold predictions
    holdout = _calibrated(params).fit(Xtr, ytr)
    metrics = metrics_at(yte, holdout.predict_proba(Xte)[:, 1], thr)
    metrics.update(n_train=int(len(Xtr)), n_holdout=int(len(Xte)))
    final = _calibrated(params).fit(X, y)
    artifact = {"model": final, "threshold": thr, "features": FEATURE_COLUMNS}
    return artifact, metrics


def save(artifact: dict, metrics: dict, out: Path, data_path: Path, n_rows: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out / ARTIFACT)
    digest = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    meta = {
        "model_version": f"{__version__}-{digest[:8]}", "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LightGBM + isotonic calibration (5-fold)", "params": PARAMS, "threshold": artifact["threshold"],
        "threshold_rule": "maximises F2 on training out-of-fold predictions", "holdout_metrics": metrics,
        "n_training_rows": n_rows, "training_data_sha256": digest, "features": artifact["features"],
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
    }
    (out / METADATA).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class Scorer:
    """Loads an artifact once and scores raw customer records."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.artifact = joblib.load(model_dir / ARTIFACT)
        self.metadata = json.loads((model_dir / METADATA).read_text(encoding="utf-8"))
        self.threshold = float(self.artifact["threshold"])
        self.version = self.metadata["model_version"]

    def score(self, records: list[dict]) -> list[dict]:
        X = build_features(pd.DataFrame(records))[self.artifact["features"]]
        p = self.artifact["model"].predict_proba(X)[:, 1]
        return [{"default_probability": round(float(v), 6), "flagged": bool(v >= self.threshold),
                 "threshold": self.threshold, "model_version": self.version} for v in p]
