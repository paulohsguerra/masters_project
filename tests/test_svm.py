"""Unit tests for src/models/svm on small hand-built tables."""
import numpy as np
import pandas as pd
import pytest

from src.models import svm

CFG = {"class_weight": "balanced", "max_iter": 5000, "C_grid": [0.1, 1.0], "bootstrap": 50, "seed": 0,
       "baseline_feature": "a"}


def test_rule_label_reads_the_outcome_triggers():
    players = pd.DataFrame(
        {
            "outcome_t1": [True, False, False, pd.NA],
            "outcome_t2": [False, True, True, pd.NA],
            "outcome_t3": [True, False, False, pd.NA],
            "outcome_t4": [True, True, False, pd.NA],
            "outcome_t5": [False, False, False, pd.NA],
        },
        index=["t3_t1", "t4_t2", "t2_only", "no_window"],
    ).astype("boolean")
    assert svm.rule_label(players).tolist() == [True, True, False, False]


def test_prediction_point_keeps_players_who_reached_day_3():
    cohort = pd.DataFrame(
        {"set": ["train", "train", "test", "train"], "active_days_in_sample": [3, 2, 5, 9]},
        index=["a", "b", "c", "d"],
    )
    assert list(svm.prediction_point(cohort, "train").index) == ["a", "d"]
    assert list(svm.prediction_point(cohort, "test").index) == ["c"]


def test_prauc_in_a_view():
    y = pd.Series([True, False, True, False])
    s = np.array([0.9, 0.8, 0.1, 0.2])
    assert svm.prauc(y, s, pd.Series([True, True, False, False])) == pytest.approx(1.0)
    assert np.isnan(svm.prauc(y, s, pd.Series([False, True, False, True])))  # no positives in the view


def test_ranking_never_reached_players_last_leaves_prauc_unchanged():
    # Why scoring only players who reached day 3 equals the whole cohort with the others ranked last.
    y = pd.Series([True, False, True, False, False])
    s = np.array([0.9, 0.8, 0.3, 0.1, -5.0])  # the last player never reached day 3
    reached = pd.Series([True, True, True, True, False])
    assert svm.prauc(y, s, reached) == pytest.approx(svm.prauc(y, s, pd.Series([True] * 5)))


def separable(n=100, seed=0):
    """Feature ``a`` separates the classes, ``b`` is noise; five folds."""
    rng = np.random.default_rng(seed)
    y = pd.Series(np.arange(n) % 4 == 0, index=[f"p{i}" for i in range(n)])
    X = pd.DataFrame({"a": y * 2.0 + rng.normal(0, 0.5, n), "b": rng.normal(0, 1, n)}, index=y.index)
    players = pd.DataFrame({"fold": np.arange(n) % 5, "stayed": y | (np.arange(n) % 3 == 0)}, index=y.index)
    return X, y, players


def test_cross_validate_scores_every_C_on_every_fold_out_of_fold():
    X, y, players = separable()
    cv, oof, coefs = svm.cross_validate(X, y, players, CFG)
    assert len(cv) == 2 * 5 and set(cv["C"]) == {0.1, 1.0}
    assert all(oof[C].notna().all() for C in CFG["C_grid"])  # every player scored by a model that did not see it
    assert all(len(coefs[C]) == 5 for C in CFG["C_grid"])
    assert (cv["prauc_reached_day3"] > 0.8).all()
    table = svm.summarise_cv(cv)
    assert list(table["C"]) == [0.1, 1.0] and "prauc_stayers_mean" in table


def test_weights_read_on_z_scores():
    X, y, _ = separable()
    scaler, model = svm.fit(X, y, 1.0, CFG)
    w = pd.Series(model.coef_[0], index=X.columns)
    assert w["a"] > 0 and abs(w["a"]) > 5 * abs(w["b"])  # the informative feature carries the score
    assert scaler.mean_ == pytest.approx(X.mean().to_numpy())


def test_baselines_and_probability():
    X, y, players = separable()
    b = svm.baselines(X["a"], y, players)
    assert b["random (base rate)"]["reached_day3"] == pytest.approx(y.mean())
    assert b["single feature (a)"]["reached_day3"] > b["random (base rate)"]["reached_day3"]
    _, oof, _ = svm.cross_validate(X, y, players, CFG)
    scaler, model = svm.fit(X, y, 1.0, CFG)
    m = {"scaler": scaler, "svm": model, "platt": svm.calibration(oof[1.0], y), "features": ["a", "b"]}
    p = svm.probability(m, X)
    assert ((p > 0) & (p < 1)).all()
    assert p[y.to_numpy()].mean() > p[~y.to_numpy()].mean()


def test_evaluate_test_scores_only_test_players_who_reached_day_3():
    X, y, players = separable(seed=1)
    cohort = players.assign(set=np.where(np.arange(len(y)) < 60, "train", "test"), active_days_in_sample=3)
    cohort.loc["p99", "active_days_in_sample"] = 2
    train = cohort.index[cohort["set"].eq("train")]
    scaler, model = svm.fit(X.loc[train], y[train], 1.0, CFG)
    out = svm.evaluate_test(X, y, cohort, {"scaler": scaler, "svm": model, "features": ["a", "b"]}, CFG)
    assert out["svm"]["reached_day3"]["players"] == 39  # 40 test players, one never reached day 3
    lo, hi = out["svm"]["reached_day3"]["ci95"]
    assert lo <= out["svm"]["reached_day3"]["prauc"] <= hi
    assert set(out) == {"svm", "single feature (a)", "random (base rate)"}
