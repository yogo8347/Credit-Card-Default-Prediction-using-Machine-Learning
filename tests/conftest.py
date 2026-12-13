import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from credit_default import model as M  # noqa: E402

DATA = ROOT / "train_dataset_final1.csv"


@pytest.fixture(scope="session")
def raw():
    return pd.read_csv(DATA)


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory, raw):
    """A small, fast model trained on 4,000 rows - enough to exercise the whole save/load/serve path."""
    sub = raw.sample(4000, random_state=0)
    M.PARAMS = {**M.PARAMS, "n_estimators": 40}
    artifact, metrics = M.train(sub)
    out = tmp_path_factory.mktemp("model")
    M.save(artifact, metrics, out, DATA, len(sub))
    return out


@pytest.fixture()
def customer(raw):
    row = raw.iloc[0]
    from credit_default.features import RAW_COLUMNS
    d = {c: (None if pd.isna(row[c]) else row[c].item() if hasattr(row[c], "item") else row[c]) for c in RAW_COLUMNS}
    return d
