"""Unit tests for src/models/nonlinear on small synthetic data."""
import numpy as np
import pandas as pd

from src.models import nonlinear

CFG = {"class_weight": "balanced", "max_iter": 5000, "C_grid": [0.01, 1.0],
       "nonlinear": {"inner_folds": 3, "rbf": {"C": [1.0], "gamma": [0.3]}, "poly2": {"C": [1.0], "gamma": [0.3]},
                     "boosting": {"max_depth": [2], "learning_rate": [0.1], "max_iter": [50],
                                  "min_samples_leaf": [10]}}}


def data(n=300, seed=0):
    """The label depends on the product of a and b only: invisible to a linear model."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = pd.Series((a * b + rng.normal(scale=0.3, size=n) > 0.5).astype(int))
    X = pd.DataFrame({"a": a, "b": b, "c_undefined": rng.integers(0, 2, n).astype(float)})
    return X, y


def test_candidates_cover_every_model_and_square_only_the_continuous_features():
    X, _ = data()
    models = nonlinear.candidates(list(X.columns), CFG)
    assert list(models) == nonlinear.MODELS
    est, grid = models["linear SVM + squares"]
    assert est[:2].fit_transform(X).shape[1] == 3 + 2  # a, b, the flag, and the squares of a and b
    assert grid == {"linearsvc__C": CFG["C_grid"]}


def test_summarise_measures_gains_against_the_linear_svm_fold_by_fold():
    t = pd.DataFrame({"fold": [0, 0, 1, 1], "model": ["linear SVM", "RBF SVM"] * 2,
                      "reached_day3": [0.40, 0.45, 0.50, 0.48], "stayers": [0.5, 0.6, 0.6, 0.5]})
    s = nonlinear.summarise(t)
    assert np.isclose(s.loc["RBF SVM", "gain_over_linear"], (0.05 - 0.02) / 2)
    assert s.loc["RBF SVM", "folds_higher"] == 1
    assert np.isclose(s.loc["RBF SVM", "reached_day3_mean"], 0.465)
    assert s.loc["linear SVM", "gain_over_linear"] == 0 and s.loc["linear SVM", "folds_higher"] == 0


def test_nested_finds_an_interaction_the_linear_svm_cannot():
    X, y = data(n=360, seed=1)
    folds, stayed = pd.Series(np.arange(360) % 3), pd.Series(np.arange(360) % 2 == 0)
    table, chosen = nonlinear.nested(X, y, folds, stayed, nonlinear.candidates(list(X.columns), CFG), 3, n_jobs=1)
    assert len(table) == 3 * len(nonlinear.MODELS)
    assert table[["reached_day3", "stayers"]].stack().between(0, 1).all()
    s = nonlinear.summarise(table)
    for m in ("linear SVM + all degree-2 terms", "polynomial SVM (degree 2)", "RBF SVM"):
        assert s.loc[m, "gain_over_linear"] > 0.1 and s.loc[m, "folds_higher"] == 3
    assert all(len(c) == 3 for c in chosen.values())
