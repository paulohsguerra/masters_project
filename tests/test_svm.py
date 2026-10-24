"""Unit tests for src/models/svm on small hand-built tables."""
import numpy as np
import pandas as pd
import pytest

from src.models import svm

CFG = {
    "class_weight": "balanced",
    "max_iter": 5000,
    "C_grid": [0.1, 1.0],
    "unlabelled_grid": ["self_train", "drop"],
    "self_training": {"margin": 1.0, "max_iter": 5},
    "population": "reached_day3",
}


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
    y = svm.rule_label(players, "(t4 and t2) or (t3 and t1)")
    assert y.tolist() == [True, True, False, False]


def test_training_labels_trust_both_ends_of_the_score():
    ids = [f"p{i}" for i in range(8)] + ["gone"]
    y = pd.Series([True, False, True, False, True, False, True, False, False], index=ids)
    stayed = pd.Series([True] * 8 + [False], index=ids)
    score = pd.Series(np.arange(8.0), index=ids[:8])  # p7 the most unusual, p0 the most typical
    lab = svm.training_labels(y, stayed, score, 0.25)
    assert lab["gone"] == 0  # non-stayers are negatives
    assert lab["p6"] == 1  # flagged and in the top quarter
    assert np.isnan(lab["p7"])  # unflagged but unusual: unlabelled
    assert lab["p1"] == 0  # unflagged and in the bottom quarter
    assert np.isnan(lab["p0"])  # flagged but typical: unlabelled
    assert lab[["p2", "p3", "p4", "p5"]].isna().all()
    everyone = svm.training_labels(y, stayed, score, 1.0)
    assert everyone.tolist() == y.astype(float).tolist()  # q = 1: the rule as it is


def test_grid_has_one_handling_when_no_one_is_unlabelled():
    g = svm.grid(CFG, [0.5, 1.0])
    assert len([x for x in g if x["q"] == 0.5]) == 4  # 2 C x 2 handlings
    assert [x["unlabelled"] for x in g if x["q"] == 1.0] == ["none", "none"]


def test_self_training_labels_clear_cases_and_drop_does_not():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(3, 0.3, size=(30, 2)), rng.normal(-3, 0.3, size=(30, 2))
    X = pd.DataFrame(np.vstack([pos, neg]), columns=["a", "b"])
    lab = pd.Series([1.0] * 10 + [np.nan] * 20 + [0.0] * 10 + [np.nan] * 20)
    # On two tight groups every decision sits near +-1, so use a margin of 0.5: every
    # unlabelled player is then a clear case and takes its own group's label.
    cfg = CFG | {"self_training": {"margin": 0.5, "max_iter": 5}}
    _, _, added = svm.fit(X, lab, 1.0, "self_train", cfg)
    assert (added["positives"], added["negatives"], added["left_unlabelled"]) == (20, 20, 0)
    _, _, none = svm.fit(X, lab, 1.0, "drop", CFG)
    assert none["positives"] == none["negatives"] == 0


def test_prauc_in_a_view():
    y = pd.Series([True, False, True, False])
    s = np.array([0.9, 0.8, 0.1, 0.2])
    assert svm.prauc(y, s, pd.Series([True, True, False, False])) == pytest.approx(1.0)
    assert np.isnan(svm.prauc(y, s, pd.Series([False, True, False, True])))  # no positives in the view


def test_population_keeps_players_who_reached_day_3():
    cohort = pd.DataFrame(
        {"set": ["train", "train", "test", "train"], "active_days_in_sample": [3, 2, 5, 9]},
        index=["a", "b", "c", "d"],
    )
    assert list(svm.population(cohort, CFG, "train").index) == ["a", "d"]
    assert list(svm.population(cohort, CFG | {"population": "cohort"}, "train").index) == ["a", "b", "d"]
    assert svm.used_views(CFG) == ["reached_day3", "stayers"]
    assert svm.used_views(CFG | {"population": "cohort"}) == svm.VIEWS


def test_ranking_never_reached_players_last_leaves_prauc_unchanged():
    # Why the reached-day-3 view equals the whole cohort with the others ranked last.
    y = pd.Series([True, False, True, False, False])
    s = np.array([0.9, 0.8, 0.3, 0.1, -5.0])  # the last player never reached day 3
    reached = pd.Series([True, True, True, True, False])
    assert svm.prauc(y, s, reached) == pytest.approx(svm.prauc(y, s, pd.Series([True] * 5)))
