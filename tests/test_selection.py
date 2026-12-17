"""Unit tests for src/models/selection on small synthetic data."""
import numpy as np
import pandas as pd

from src.models import selection, svm

CFG = {"class_weight": "balanced", "max_iter": 5000}
SCFG = {"inner_folds": 3, "seed": 0, "l1_C_grid": [0.001, 0.1]}


def data(n=300, seed=0):
    """Two informative features and two pure-noise ones; five folds."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    idx = [f"p{i}" for i in range(n)]
    y = pd.Series((2 * a + b + rng.normal(scale=0.5, size=n)) > 1.2, index=idx)
    X = pd.DataFrame({"a": a, "b": b, "noise1": rng.normal(size=n), "noise2": rng.normal(size=n)}, index=idx)
    players = pd.DataFrame({"fold": np.arange(n) % 5, "stayed": y | (np.arange(n) % 3 == 0)}, index=idx)
    return X, y, players


def score_on(X, y):
    return lambda cols: selection.inner_prauc(X, y.astype(int), cols, 1.0, CFG, 3, 0)


def test_forward_stepwise_adds_the_informative_features_first():
    X, y, _ = data()
    path = selection.stepwise(X, y, list(X.columns), "forward", score_on(X, y))
    assert [p[0][-1] for p in path][:2] == ["a", "b"]
    assert len(path) == 4 and set(path[-1][0]) == set(X.columns)  # the path ends with every feature in


def test_backward_stepwise_starts_full_and_keeps_the_informative_ones():
    X, y, _ = data(seed=1)
    path = selection.stepwise(X, y, list(X.columns), "backward", score_on(X, y))
    assert set(path[0][0]) == set(X.columns) and len(path[-1][0]) == 1
    assert {"a", "b"} <= set(selection.best_on_path(path))


def test_best_on_path_prefers_the_smaller_subset_on_a_tie():
    path = [(["a"], 0.5), (["a", "b"], 0.6), (["a", "b", "c"], 0.6)]
    assert selection.best_on_path(path) == ["a", "b"]


def test_l1_select_reports_the_kept_features():
    X, y, _ = data(seed=2)
    C, kept, m = selection.l1_select(X, y.astype(int), list(X.columns), CFG, SCFG, seed=0)
    assert C in SCFG["l1_C_grid"]
    assert {"a", "b"} <= set(kept)
    assert len(m[-1].coef_[0]) == 4


def test_all_features_reproduces_the_svm_on_the_same_folds():
    X, y, players = data(seed=3)
    table, kept, paths = selection.nested(X, y, players, 1.0, CFG, SCFG)
    cv, _, _ = svm.cross_validate(X, y, players, CFG | {"C_grid": [1.0]})
    assert np.allclose(table["all features reached_day3"].to_numpy(), cv["prauc_reached_day3"].to_numpy())
    assert np.allclose(table["all features stayers"].to_numpy(), cv["prauc_stayers"].to_numpy())


def test_nested_scores_every_method_on_every_fold_and_view():
    X, y, players = data(n=240, seed=4)
    table, kept, paths = selection.nested(X, y, players, 1.0, CFG, SCFG)
    assert list(table.index) == [0, 1, 2, 3, 4]
    for m in selection.METHODS:
        for w in svm.VIEWS:
            assert table[f"{m} {w}"].between(0, 1).all()
        assert len(kept[m]) == 5
    assert (table["all features n"] == 4).all()
    assert paths["forward"][0][0]["features"] == ["a"]
    assert len(paths["backward"][0][0]["features"]) == 4
