"""Unit tests for src/labelling/cluster on small hand-built tables."""
import numpy as np
import pandas as pd
import pytest

from src.labelling import cluster

CFG = {"min_samples_per_feature": 2, "eps": "knee", "metric": "euclidean"}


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
    assert list(f.columns) == cluster.ALL_FEATURES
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
    o = cluster.overlay(kind, lab, cluster.KINDS["dbscan"])["rule"]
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


def test_vif_matches_the_regression_definition():
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    x = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.5, size=500), "c": rng.normal(size=500)})
    for col in x:
        others = np.c_[np.ones(len(x)), x.drop(columns=col).to_numpy()]
        fitted = others @ np.linalg.lstsq(others, x[col].to_numpy(), rcond=None)[0]
        r2 = 1 - ((x[col] - fitted) ** 2).sum() / ((x[col] - x[col].mean()) ** 2).sum()
        assert cluster.vif(x)[col] == pytest.approx(1 / (1 - r2))


def test_collinearity_names_the_most_correlated_pair():
    rng = np.random.default_rng(2)
    a = rng.normal(size=300)
    x = pd.DataFrame({"a": a, "b": rng.normal(size=300), "c": a + rng.normal(scale=0.1, size=300)})
    c = cluster.collinearity(x)
    assert sorted(c["max_abs_r_pair"]) == ["a", "c"]
    assert c["max_abs_r"] > 0.9
    assert c["vif"]["b"] == pytest.approx(1, abs=0.05)


def test_compare_two_fits():
    a = pd.Series(["core", "core", "noise", "noise", "border"])
    b = pd.Series(["core", "noise", "noise", "core", "core"])
    c = cluster.compare(a, b, "dbscan", "dbscan")
    assert c["kinds"]["noise"]["noise"] == 1
    assert c["kinds"]["core"]["noise"] == 1
    assert c["kinds"]["border"]["core"] == 1
    assert c["highlight_jaccard"] == pytest.approx(1 / 3, abs=1e-4)  # 1 shared of 3 in either


def test_compare_kmeans_with_dbscan():
    a = pd.Series(["casual", "intensive", "intensive", "trimmed"])
    b = pd.Series(["core", "core", "noise", "noise"])
    c = cluster.compare(a, b, "kmeans", "dbscan")
    assert c["kinds"]["intensive"] == {"core": 1, "border": 0, "noise": 1}
    assert c["kinds"]["trimmed"]["noise"] == 1
    assert c["highlight_jaccard"] == pytest.approx(1 / 3, abs=1e-4)  # intensive vs noise


KMEANS = {"trim": 0.05, "runs": 10, "seed": 0, "max_iter": 100, "k_range": [2, 3]}


def two_groups(seed=0):
    """40 quiet players, 40 heavy players and 2 far outliers."""
    rng = np.random.default_rng(seed)
    quiet = rng.normal([0.5, 1, 0], 0.2, size=(40, 3))
    heavy = rng.normal([2.5, 6, 0], 0.2, size=(40, 3))
    far = np.array([[1.5, 3.5, 30.0], [1.5, 3.5, -30.0]])
    return pd.DataFrame(np.r_[quiet, heavy, far], columns=["ngames", "ndays", "payout_total"])


def test_trimmed_kmeans_trims_the_far_points_and_splits_the_groups():
    z = cluster.standardise(two_groups())[0].to_numpy()
    labels, centres, criterion = cluster.trimmed_kmeans(z, 2, trim=0.025, runs=5, seed=0)
    assert (labels == -1).sum() == 2 and (labels[-2:] == -1).all()  # ceil(0.975 x 82) = 80 kept
    assert len(set(labels[:40])) == 1 and len(set(labels[40:80])) == 1 and labels[0] != labels[40]
    assert centres.shape == (2, 3) and criterion > 0


def test_trimmed_kmeans_is_reproducible():
    z = cluster.standardise(two_groups(1))[0].to_numpy()
    a = cluster.trimmed_kmeans(z, 2, 0.05, runs=5, seed=7)
    b = cluster.trimmed_kmeans(z, 2, 0.05, runs=5, seed=7)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]


def test_run_kmeans_names_the_busier_cluster_intensive():
    out, params = cluster.run_kmeans(two_groups(), KMEANS | {"trim": 0.025})
    assert set(out["kind"].iloc[:40]) == {"casual"} and set(out["kind"].iloc[40:80]) == {"intensive"}
    assert out["kind"].iloc[80:].tolist() == ["trimmed", "trimmed"]
    assert out["cluster"].iloc[[0, 40, 80]].tolist() == [0, 1, -1]
    assert params["centres_z"]["intensive"]["ngames"] > params["centres_z"]["casual"]["ngames"]
    assert params["silhouette"] > 0.8  # two tight, far-apart groups


def test_silhouette_dunn_ignores_trimmed_points():
    z = np.array([[0.0], [1.0], [10.0], [11.0], [500.0]])
    labels = np.array([0, 0, 1, 1, -1])
    sd = cluster.silhouette_dunn(z, labels)
    assert sd["dunn"] == pytest.approx(9.0)  # closest pair across clusters 9, widest cluster 1
    # Each point: 1 - (mean distance in its cluster) / (mean distance to the other cluster).
    assert sd["silhouette"] == pytest.approx(np.mean([1 - 1 / 10.5, 1 - 1 / 9.5, 1 - 1 / 9.5, 1 - 1 / 10.5]), abs=1e-4)


def test_k_sweep_reports_every_k():
    rows = cluster.k_sweep(two_groups(), KMEANS)
    assert [r["k"] for r in rows] == [2, 3]
    assert rows[0]["silhouette"] > rows[1]["silhouette"]  # two groups: k = 2 fits best


def test_play_features_length_and_value_of_play():
    bets = aligned(
        [
            ("a", 0, 1, "observation", 5.0, 0.0, 0.5),  # ignored
            # day 4: a 40-minute session (0, 30, 40), then a one-bet session at 200
            ("a", 3 * DAY, 4, "outcome", 0.1, 0.0, 0.5),
            ("a", 3 * DAY + 30, 4, "outcome", 1.0, 0.0, 0.5),
            ("a", 3 * DAY + 40, 4, "outcome", 0.1, 0.0, 0.5),
            ("a", 3 * DAY + 200, 4, "outcome", 1.0, 0.0, 0.5),
            # day 5: a 10-minute session
            ("a", 4 * DAY, 5, "outcome", 0.1, 0.0, 0.5),
            ("a", 4 * DAY + 10, 5, "outcome", 1.0, 0.0, 0.5),
        ]
    )
    f = cluster.features(bets, pd.Index(["a"]), session_gap_minutes=60).loc["a"]
    assert f["bets_per_day_log10"] == pytest.approx(np.log10(6 / 2))
    assert f["session_median_min_log10"] == pytest.approx(np.log10(1 + 10))  # sessions of 40, 0 and 10 min
    log_gbp = np.log10([10, 100, 10, 100, 10, 100])  # stakes x 100 GBP per ETH
    assert f["bet_gbp_mean_log10"] == pytest.approx(log_gbp.mean())
    assert f["bet_gbp_sd_log10"] == pytest.approx(log_gbp.std())


def test_one_bet_player_has_zero_length_and_spread():
    bets = aligned([("a", 0, 4, "outcome", 0.1, 0.0, 0.5)])
    f = cluster.features(bets, pd.Index(["a"]), session_gap_minutes=60).loc["a"]
    assert (f["bets_per_day_log10"], f["session_median_min_log10"], f["bet_gbp_sd_log10"]) == (0, 0, 0)
    assert f["bet_gbp_mean_log10"] == pytest.approx(1.0)  # 0.1 ETH x 100 = 10 GBP
