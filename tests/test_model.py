import numpy as np

from credit_default.model import Scorer


def test_holdout_metrics_are_recorded_and_sane(trained_dir):
    scorer = Scorer(trained_dir)
    m = scorer.metadata["holdout_metrics"]
    assert 0.6 < m["roc_auc"] <= 1 and 0 <= m["brier"] <= 0.25
    assert m["n_train"] + m["n_holdout"] == scorer.metadata["n_training_rows"]
    assert 0.05 <= scorer.threshold <= 0.95
    assert len(scorer.metadata["training_data_sha256"]) == 64


def test_scoring_is_deterministic_and_in_unit_interval(trained_dir, customer):
    s = Scorer(trained_dir)
    a, b = s.score([customer]), s.score([customer])
    assert a == b and 0 <= a[0]["default_probability"] <= 1
    assert a[0]["flagged"] == (a[0]["default_probability"] >= s.threshold)


def test_a_clearly_delinquent_customer_scores_higher_than_a_clean_one(trained_dir, customer):
    s = Scorer(trained_dir)
    clean = {**customer, **{f"pay_{k}": -1 for k in (0, 2, 3, 4, 5, 6)}}
    bad = {**customer, **{f"pay_{k}": 3 for k in (0, 2, 3, 4, 5, 6)}}
    p_clean, p_bad = (r["default_probability"] for r in s.score([clean, bad]))
    assert p_bad > p_clean


def test_missing_age_is_scored_not_crashed(trained_dir, customer):
    customer["age"] = None
    assert np.isfinite(Scorer(trained_dir).score([customer])[0]["default_probability"])
