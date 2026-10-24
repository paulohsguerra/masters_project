"""Unit tests for src/labelling/unusualness on small hand-built tables."""
import numpy as np
import pandas as pd
import pytest

from src.labelling import unusualness

CFG = {"k_sensitivity": [1, 2], "top_share": 0.25}
K = 2


def test_knn_score_leaves_each_point_out_of_its_own_neighbours():
    z = np.array([[0.0], [1.0], [3.0]])
    assert unusualness.knn_score(z, 1).tolist() == [1.0, 1.0, 2.0]
    assert unusualness.knn_score(z, 2).tolist() == [2.0, 1.5, 2.5]  # mean of the 2 nearest others


def test_knn_score_scores_new_points_against_the_reference():
    z = np.array([[0.0], [1.0], [3.0]])
    assert unusualness.knn_score(z, 1, z_query=np.array([[10.0]])).tolist() == [7.0]
    # a new point sitting on a reference point is 0 from it; a training point is not its own neighbour
    assert unusualness.knn_score(z, 1, z_query=np.array([[1.0]])).tolist() == [0.0]


def test_score_is_highest_for_the_outlier_and_uses_z_scores():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40) * 1000})
    x.loc[40] = [8.0, 0.0]  # far out on a, ordinary on b
    s = unusualness.score(x, 3)
    assert s.idxmax() == 40  # found although b's raw scale is 1,000 times larger


def test_deciles_run_from_most_typical_to_most_unusual():
    d = unusualness.deciles(pd.Series(np.arange(100.0)))
    assert d.iloc[0] == 1 and d.iloc[-1] == 10
    assert d.value_counts().eq(10).all()


def test_agreement_and_by_decile():
    s = pd.Series(np.arange(8.0))
    lab = pd.DataFrame({"rule": [False] * 6 + [True] * 2, "never": [False] * 8})
    a = unusualness.agreement(s, lab, top_share=0.25)
    assert "never" not in a  # no positives: no AUC
    assert a["rule"]["auc"] == 1.0 and a["rule"]["base_rate"] == 0.25
    assert a["rule"]["flagged_share_of_top"] == 1.0 and a["rule"]["top_share_of_flagged"] == 1.0
    by = unusualness.by_decile(pd.Series(np.arange(20.0)), pd.DataFrame({"rule": [False] * 18 + [True] * 2}))
    assert by.loc[10, "rule"] == 1.0 and by.loc[1:9, "rule"].eq(0).all()


def test_fold_stability_and_k_sensitivity():
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
    folds = pd.Series(np.arange(60) % 3, index=x.index)
    base = unusualness.score(x, K)
    rows = unusualness.fold_stability(x, folds, K, CFG["top_share"], base)
    assert [r["fold_left_out"] for r in rows] == [0, 1, 2] and all(r["players"] == 40 for r in rows)
    assert all(-1 <= r["spearman_with_full_fit"] <= 1 for r in rows)
    flagged = pd.Series(base > base.median())
    sens = unusualness.k_sensitivity(x, CFG["k_sensitivity"], CFG["top_share"], base, flagged)
    assert [r["k"] for r in sens] == [1, 2]
    assert sens[1]["spearman_with_chosen_k"] == pytest.approx(1.0)


def test_build_scores_every_feature_set():
    rng = np.random.default_rng(2)
    ids = pd.Index([f"p{i}" for i in range(40)], name="player_id")
    clusters = pd.DataFrame(rng.normal(size=(40, 3)), index=ids, columns=["a", "b", "c"])
    players = pd.DataFrame(
        {"stayed": True, "fold": np.arange(40) % 4, **{f"outcome_t{i}": rng.random(40) < 0.3 for i in range(1, 6)}},
        index=ids,
    )
    params = {
        "clustering": {"feature_sets": {"all": ["a", "b", "c"], "two": ["a", "b"]}},
        "unusualness": {"feature_sets": ["all", "two"], "k_per_feature": 2, "k_sensitivity": [3], "top_share": 0.25},
    }
    table, summary = unusualness.build(clusters, players, params)
    assert list(table.columns) == [f"{c}_{n}" for n in ("all", "two") for c in ("score", "percentile", "decile")]
    assert summary["rounds"]["all"]["k"] == 6 and summary["rounds"]["two"]["k"] == 4
    assert summary["rounds"]["two"]["features"] == ["a", "b"]
    assert -1 <= summary["comparison"]["all vs two"]["spearman"] <= 1
