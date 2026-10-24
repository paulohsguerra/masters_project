"""Unit tests for src/models/selection on small synthetic data."""
import numpy as np
import pandas as pd

from src.models import selection

CFG = {"class_weight": "balanced", "max_iter": 5000, "selection": {"inner_folds": 3, "l1_C_grid": [0.001, 0.1]}}


def data(n=300, seed=0):
    """Two informative features and two pure-noise ones."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = pd.Series(((2 * a + b + rng.normal(scale=0.5, size=n)) > 1.2).astype(int))
    X = pd.DataFrame({"a": a, "b": b, "noise1": rng.normal(size=n), "noise2": rng.normal(size=n)})
    return X, y


def test_forward_stepwise_adds_the_informative_features_first():
    X, y = data()
    path = selection.stepwise(X, y, list(X.columns), "forward", 1.0, CFG, seed=0)
    assert [p[0][-1] for p in path][:2] == ["a", "b"]
    assert len(path) == 4 and set(path[-1][0]) == set(X.columns)  # the path ends with every feature in


def test_backward_stepwise_starts_full_and_keeps_the_informative_ones():
    X, y = data(seed=1)
    path = selection.stepwise(X, y, list(X.columns), "backward", 1.0, CFG, seed=0)
    assert set(path[0][0]) == set(X.columns) and len(path[-1][0]) == 1
    assert {"a", "b"} <= set(selection.best_on_path(path))


def test_best_on_path_prefers_the_smaller_subset_on_a_tie():
    path = [(["a"], 0.5), (["a", "b"], 0.6), (["a", "b", "c"], 0.6)]
    assert selection.best_on_path(path) == ["a", "b"]


def test_l1_select_reports_the_kept_features():
    X, y = data(seed=2)
    C, kept, m = selection.l1_select(X, y, list(X.columns), CFG, seed=0)
    assert C in CFG["selection"]["l1_C_grid"]
    assert {"a", "b"} <= set(kept)
    assert len(m[-1].coef_[0]) == 4


def test_nested_scores_every_method_on_every_fold():
    X, y = data(n=240, seed=3)
    folds = pd.Series(np.arange(240) % 3)
    table, kept, paths = selection.nested(X, y, folds, list(X.columns), 1.0, CFG)
    assert list(table.index) == [0, 1, 2]
    for m in selection.METHODS:
        assert table[m].between(0, 1).all() and len(kept[m]) == 3
    assert (table["all features n"] == 4).all()
    assert [p["added"] for p in paths[0]][0] == "a"
