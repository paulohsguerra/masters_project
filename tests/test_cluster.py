"""Unit tests for src/labelling/cluster on small hand-built tables."""
import numpy as np
import pandas as pd
import pytest

from src.labelling import cluster

CFG = {"min_samples_per_feature": 2, "eps": "knee", "metric": "euclidean",
       "sensitivity": {"min_samples_per_feature": [1, 2], "eps_factors": [1.0, 1.25]}}


def aligned(rows, gbp_per_eth=100.0):
    """rows: (player, minutes since first bet, active day, window, bet, payout, win probability).
    One flat ETH/GBP rate."""
    df = pd.DataFrame(
        rows,
        columns=[
            "player_id",
            "t_rel_minutes",
            "active_day",
            "window",
            "bet_size",
            "payout_size",
            "success_probability",
        ],
    )
    return df.assign(bet_size_gbp=df["bet_size"] * gbp_per_eth)


DAY = 24 * 60


@pytest.fixture
def bets():
    return aligned(
        [
            # a: observation bets are ignored; outcome on active days 4 and 5
            ("a", 0, 1, "observation", 5.0, 0.0, 0.5),
            ("a", 3 * DAY, 4, "outcome", 0.1, 0.0, 0.5),
            ("a", 3 * DAY + 30, 4, "outcome", 0.1, 0.2, 0.5),
            ("a", 3 * DAY + 200, 4, "outcome", 1.0, 0.0, 0.25),  # 170 min later: new session
            ("a", 5 * DAY, 5, "outcome", 0.1, 0.0, 0.75),
            ("a", 30 * DAY, 11, "outside", 9.0, 0.0, 0.5),
            # b: did not stay, so no outcome bets
            ("b", 0, 1, "observation", 0.1, 0.0, 0.5),
        ]
    )


def test_features_use_only_the_outcome_window(bets):
    f = cluster.features(bets, pd.Index(["a", "b"]), session_gap_minutes=60)
    assert list(f.index) == ["a"]  # b has no outcome bets
    assert list(f.columns) == cluster.FEATURES
    a = f.loc["a"]
    assert a["ngames"] == pytest.approx(np.log10(4))
    assert a["ndays"] == 2
    assert a["session_per_day"] == pytest.approx(3 / 2)  # 2 sessions on day 4, 1 on day 5
    assert a["pwin_median"] == pytest.approx(50)
    assert a["pwin_width"] == pytest.approx(50)
    assert a["bet_max_log10"] == pytest.approx(0.0)  # the 9 ETH bet is outside the window
    assert a["bet_mean_log10"] == pytest.approx((3 * -1 + 0) / 4)
    assert a["payout_total"] == pytest.approx(0.2 - 1.3)


def test_sessions_break_only_on_gaps_longer_than_the_session_gap():
    bets = aligned(
        [
            ("a", 0, 4, "outcome", 0.1, 0.0, 0.5),
            ("a", 60, 4, "outcome", 0.1, 0.0, 0.5),  # exactly 60 min: same session
            ("a", 121, 4, "outcome", 0.1, 0.0, 0.5),  # 61 min: new session
        ]
    )
    f = cluster.features(bets, pd.Index(["a"]), session_gap_minutes=60)
    assert f.loc["a", "session_per_day"] == 2


def test_training_stayers():
    players = pd.DataFrame(
        {
            "cohort": [True, True, True, False],
            "set": ["train", "train", "test", "train"],
            "stayed": [True, False, True, True],
        },
        index=["keep", "not_stayed", "test", "left_censored"],
    )
    assert list(cluster.training_stayers(players)) == ["keep"]


def test_k_distance_counts_the_point_itself():
    z = np.array([[0.0], [1.0], [3.0], [6.0]])
    assert cluster.k_distance(z, 1).tolist() == [0, 0, 0, 0]
    assert cluster.k_distance(z, 2).tolist() == [1, 1, 2, 3]


def test_knee_is_where_a_flat_curve_turns_up():
    d = np.r_[np.linspace(1, 1.2, 90), np.linspace(2, 20, 10)]
    assert cluster.knee(d) == 89  # the last point before the climb
    assert cluster.knee(np.ones(5)) == 0


def test_choose_eps():
    kdist = np.r_[np.linspace(1, 1.2, 90), np.linspace(5, 50, 10)]
    assert cluster.choose_eps(kdist, 0.5) == 0.5
    assert 1.1 < cluster.choose_eps(kdist, "knee") < 5


def test_fit_core_border_noise():
    z = np.array([[0.0], [0.1], [0.2], [1.0], [10.0]])
    out = cluster.fit(z, eps=0.85, min_samples=3, metric="euclidean")
    # 0.0, 0.1 and 0.2 each have 3 points within 0.85; 1.0 is within reach of 0.2
    # but has only 2 points itself; 10.0 is alone.
    assert out["kind"].tolist() == ["core", "core", "core", "border", "noise"]
    assert out["cluster"].tolist() == [0, 0, 0, 0, -1]


def test_overlay_counts_flagged_players_per_kind():
    kind = pd.Series(["core", "core", "border", "noise"])
    lab = pd.DataFrame({"rule": [True, False, True, True]}).astype("boolean")
    o = cluster.overlay(kind, lab)["rule"]
    assert (o["core"]["flagged"], o["core"]["rate"]) == (1, 0.5)
    assert (o["border"]["flagged"], o["noise"]["flagged"]) == (1, 1)
    assert o["flagged_total"] == 3
    assert o["noise"]["share_of_flagged"] == pytest.approx(1 / 3, abs=1e-4)


def test_run_dbscan_is_fitted_on_its_input_only():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(60, 2)), columns=["u", "v"])
    x.loc[59] = [12.0, -12.0]
    out, params = cluster.run_dbscan(x, CFG)
    assert params["min_samples"] == 4  # 2 per feature x 2 features
    assert out.loc[59, "kind"] == "noise"
    assert params["scaler"].mean_ == pytest.approx(x.mean().to_numpy())
    assert out[["z_u", "z_v"]].mean().abs().max() < 1e-9


def test_jaccard():
    a = pd.Series([True, True, False, False])
    assert cluster.jaccard(a, pd.Series([True, False, True, False])) == pytest.approx(1 / 3)
    assert cluster.jaccard(~a & a, ~a & a) == 1.0  # both empty


def test_build_clusters_training_stayers_on_the_configured_features():
    rng = np.random.default_rng(0)
    rows, ids = [], [f"p{i}" for i in range(40)]
    for i, pid in enumerate(ids):
        stake = 50.0 if i == 0 else rng.uniform(0.05, 0.2)  # p0 bets big: the outlier
        for k in range(3 + i % 3):
            rows.append((pid, (3 + k) * DAY + rng.uniform(0, 30), 4 + k, "outcome", stake, rng.uniform(0, 0.3), 0.5))
    rows.append(("test_player", 3 * DAY, 4, "outcome", 99.0, 0.0, 0.5))  # never read
    players = pd.DataFrame(
        {
            "cohort": True,
            "set": ["train"] * 40 + ["test"],
            "stayed": True,
            "fold": [i % 5 for i in range(40)] + [-1],
            **{f"outcome_t{m}": [i == 0 for i in range(41)] for m in range(1, 6)},
        },
        index=ids + ["test_player"],
    )
    params = {"dbscan": CFG | {"features": ["ngames", "bet_max_log10"]}}
    table, summary = cluster.build(aligned(rows), players, params, session_gap_minutes=60)
    assert list(table.index) == sorted(ids)  # training stayers only
    assert summary["features"] == ["ngames", "bet_max_log10"]
    assert summary["fit"]["min_samples"] == 4
    assert table.loc["p0", "kind"] == "noise"
    assert summary["rule_overlay"]["rule"]["noise"]["flagged"] == 1  # p0 is flagged and noise
    assert [r["fold_left_out"] for r in summary["fold_stability"]] == [0, 1, 2, 3, 4]
    assert len(summary["sensitivity"]) == 4  # 2 min_samples x 2 eps factors
    with pytest.raises(ValueError, match="not clustering features"):
        cluster.build(aligned(rows), players, {"dbscan": CFG | {"features": ["bets_per_day_log10"]}}, 60)
