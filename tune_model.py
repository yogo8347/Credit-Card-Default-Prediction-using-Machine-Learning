"""Leak-free tuning of a LightGBM default model.

Protocol (no test-set peeking):
  1. Hold out 20% of the ORIGINAL rows (stratified) as a final test set, untouched.
  2. On the other 80%, random-search LightGBM hyper-parameters with 5-fold CV,
     scored by PR-AUC (the right metric at a ~19% default rate). Two imbalance
     strategies are searched: class_weight="balanced" and plain (no reweighting).
     SMOTE is not used: honest_evaluation.py shows it adds nothing for the trees here.
  3. Refit the winner on all 80%, calibrate probabilities (isotonic, CV inside the 80%),
     choose the F2 threshold on out-of-fold training predictions, and score ONCE on
     the held-out 20%.

Run:  python tune_model.py [--trials 40]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)

from honest_evaluation import SEED, best_f2_threshold, load, report

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()

    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    base = LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1)
    default_cv = cross_val_predict(base.set_params(class_weight="balanced"), Xtr, ytr, cv=cv,
                                   method="predict_proba")[:, 1]
    print(f"train rows={len(Xtr)}  test rows={len(Xte)}  default rate={y.mean():.3f}")
    print(f"default LightGBM (balanced) CV PR-AUC on train part: "
          f"{average_precision_score(ytr, default_cv):.4f}")

    space = {
        "n_estimators": [100, 200, 300, 500],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
        "num_leaves": [4, 7, 15, 31],
        "min_child_samples": [20, 50, 100, 200],
        "subsample": [0.6, 0.8, 1.0], "subsample_freq": [1],
        "colsample_bytree": [0.5, 0.7, 1.0],
        "reg_lambda": [0.0, 1.0, 5.0, 20.0],
        "class_weight": ["balanced", None],
    }
    search = RandomizedSearchCV(base, space, n_iter=args.trials, scoring="average_precision",
                                cv=cv, random_state=SEED, n_jobs=1, refit=True)
    search.fit(Xtr, ytr)
    print(f"best CV PR-AUC: {search.best_score_:.4f}")
    print("best params:", search.best_params_)

    best = search.best_estimator_
    # Calibrate, then pick the threshold from out-of-fold predictions on the training part.
    cal = CalibratedClassifierCV(best, method="isotonic", cv=5)
    oof = cross_val_predict(cal, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    thr = best_f2_threshold(ytr, oof)
    cal.fit(Xtr, ytr)
    proba = cal.predict_proba(Xte)[:, 1]
    print(f"\nF2 threshold chosen on training out-of-fold predictions: {thr:.2f}")

    ref = LGBMClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)
    ref_p = ref.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    out = pd.DataFrame({
        "Untuned LightGBM, thr 0.50": report(yte, ref_p, 0.5),
        "Tuned+calibrated, thr 0.50": report(yte, proba, 0.5),
        "Tuned+calibrated, tuned thr": report(yte, proba, thr),
    }).T
    print("\nHeld-out test set (20% of original rows, natural default rate):")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
