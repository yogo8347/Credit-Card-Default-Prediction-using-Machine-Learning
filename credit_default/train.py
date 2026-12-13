"""Train and save the serving artifact:  python -m credit_default.train --data train_dataset_final1.csv --out model"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .model import save, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train_dataset_final1.csv")
    ap.add_argument("--out", default="model")
    args = ap.parse_args()
    raw = pd.read_csv(args.data)
    artifact, metrics = train(raw)
    meta = save(artifact, metrics, Path(args.out), Path(args.data), len(raw))
    print(json.dumps({"model_version": meta["model_version"], "holdout_metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
