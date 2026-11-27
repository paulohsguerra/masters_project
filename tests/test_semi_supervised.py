"""Unit tests for src/models/semi_supervised on small hand-built tables."""
import numpy as np
import pandas as pd
import pytest

from src.models import semi_supervised as ss

SVM = {"class_weight": "balanced", "max_iter": 5000, "C_grid": [0.1, 1.0]}
ST = {"margin": 1.0, "max_iter": 10}
DBSCAN = {"features": ["f1", "f2"], "min_samples_per_feature": 2, "eps": "knee", "metric": "euclidean",
          "sensitivity": {"min_samples_per_feature": [1, 2], "eps_factors": [0.75, 1.0]}}
PARAMS = {"svm": SVM, "dbscan": DBSCAN, "semi_supervised": {"unlabelled_grid": ["self_train", "drop"],
                                                             "self_training": ST}}


def test_settings_mark_the_dbscan_blocks_own_setting():
    s = ss.settings(DBSCAN)
    assert [(r["min_samples"], r["eps_factor"]) for r in s] == [(2, 0.75), (2, 1.0), (4, 0.75), (4, 1.0)]
    assert [r["default"] for r in s] == [False, False, False, True]
    # A grid without the own setting gets it added, first.
    s = ss.settings(DBSCAN | {"sensitivity": {"min_samples_per_feature": [1], "eps_factors": [1.0]}})
    assert [(r["min_samples"], r["default"]) for r in s] == [(4, True), (2, False)]


def test_confident_labels_trust_the_rule_where_dbscan_agrees():
    idx = ["flag_noise", "flag_cluster", "clean_noise", "clean_cluster", "left"]
    y = pd.Series([True, True, False, False, False], index=idx)
    stayed = pd.Series([True, True, True, True, False], index=idx)
    is_noise = pd.Series([True, False, True, False], index=idx[:4])  # who did not stay is not clustered
    lab = ss.confident_labels(y, stayed, is_noise)
    assert lab.tolist()[0] == 1.0 and lab.tolist()[3:] == [0.0, 0.0]
    assert lab[["flag_cluster", "clean_noise"]].isna().all()  # where the rule and DBSCAN disagree
    n = ss.counts(lab, y)
    assert n == {"positives": 1, "negatives": 2, "unlabelled": 2,
                 "unlabelled_flagged_in_cluster": 1, "unlabelled_unflagged_noise": 1}
    with pytest.raises(ValueError, match="no DBSCAN result"):
        ss.confident_labels(y, stayed, is_noise.drop("clean_cluster"))


def separable(n=120, seed=0):
    """Feature ``a`` separates the classes; five folds; every positive stayed."""
    rng = np.random.default_rng(seed)
    idx = [f"p{i}" for i in range(n)]
    y = pd.Series(np.arange(n) % 4 == 0, index=idx)
    X = pd.DataFrame({"a": y * 2.0 + rng.normal(0, 0.5, n), "b": rng.normal(0, 1, n)}, index=idx)
    players = pd.DataFrame({"fold": np.arange(n) % 5, "stayed": y | (np.arange(n) % 3 == 0)}, index=idx)
    return X, y, players


def test_fit_drop_ignores_the_unlabelled_and_self_training_labels_them():
    X, y, _ = separable()
    lab = y.astype(float).where(np.arange(len(y)) % 3 != 0)  # a third unlabelled, of both classes
    _, _, added = ss.fit(X, lab, 1.0, "drop", SVM, ST)
    assert added == {"rounds": 0, "positives": 0, "negatives": 0}
    scaler, model, added = ss.fit(X, lab, 1.0, "self_train", SVM, ST)
    assert added["rounds"] >= 1 and added["positives"] > 0 and added["negatives"] > 0
    assert added["positives"] + added["negatives"] <= int(lab.isna().sum())
    assert scaler.mean_ == pytest.approx(X.mean().to_numpy())  # the scaler sees every player, labelled or not
    with pytest.raises(ValueError, match="unknown handling"):
        ss.fit(X, lab, 1.0, "keep", SVM, ST)


def test_cross_validate_refits_dbscan_on_training_fold_stayers_only(monkeypatch):
    X, y, players = separable()
    stayers = players.index[players["stayed"]]
    cx = pd.DataFrame({"f1": X.loc[stayers, "a"], "f2": X.loc[stayers, "b"]})
    seen = []

    def noise(x, dcfg, min_samples, eps_factor):
        seen.append(set(x.index))
        return pd.Series(y[x.index].to_numpy(), index=x.index)  # every flagged stayer is noise

    monkeypatch.setattr(ss, "noise", noise)
    cv = ss.cross_validate(X, y, players, cx, PARAMS)
    n_settings = len(ss.settings(DBSCAN))
    assert len(seen) == 5 * n_settings
    for f in range(5):
        fold_seen = seen[f * n_settings:(f + 1) * n_settings]
        train_stayers = set(players.index[players["fold"].ne(f) & players["stayed"]])
        assert all(s == train_stayers for s in fold_seen)  # no validation player shapes a training label
    assert len(cv) == 5 * n_settings * 2 * 2
    assert (cv["positives"] == cv["fold"].map(lambda f: int(y[players["fold"].ne(f)].sum()))).all()
    assert (cv["prauc_reached_day3"] > 0.8).all()  # with every positive trusted, ``a`` still separates

    table = ss.summarise_cv(cv)
    assert len(table) == n_settings * 2 * 2 and {"prauc_stayers_mean", "positives", "unlabelled"} <= set(table)
    best = ss.best_per_setting(table)
    assert len(best) == n_settings and best["default"].sum() == 1
