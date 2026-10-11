"""Unit tests for src/evaluation/split on small hand-built bet tables."""
import pandas as pd

from src.data.eth_gbp import add_gbp
from src.evaluation import split
from src.features.common import index_bets

THRESHOLDS = {
    "long_session_minutes": 60,
    "daily_active_hours": 6,
    "extreme_loss_gbp_30d": 500,
    "heavy_loss_gbp_30d": 150,
    "top_wagered_percentile": 95,
}


def bets(rows, gbp_per_eth=100.0):
    """rows: (player, 'YYYY-MM-DD HH:MM', bet, payout). Calendar bets, one flat ETH/GBP rate."""
    df = pd.DataFrame(rows, columns=["player_id", "bet_time", "bet_size", "payout_size"])
    df["bet_time"] = pd.to_datetime(df["bet_time"])
    df["payout_time"] = df["bet_time"]
    df["provider"] = "etheroll"
    df["game_type"] = "roll"
    df["success_probability"] = 0.5
    days = pd.date_range(df["bet_time"].min().normalize(), df["bet_time"].max(), freq="D")
    return add_gbp(df, pd.Series(gbp_per_eth, index=days))


def prepared(rows, ks, horizons, left_censor_days=0):
    """Player table, aligned bets, landmark rows and full-history index for ``rows``."""
    b = bets(rows)
    players = split.player_table(b, THRESHOLDS, 60, left_censor_days)
    aligned = split.align_time(b)
    lm = split.landmarks(aligned, players, ks, horizons, exclude_left_censored=False)
    return players, aligned, lm, index_bets(split.to_clock(aligned), 60)


def test_align_time_starts_each_player_at_zero_and_keeps_days():
    b = bets(
        [
            ("a", "2019-01-01 10:00", 1.0, 0.0),
            ("a", "2019-01-01 10:15", 1.0, 0.0),
            ("a", "2019-01-03 09:00", 1.0, 0.0),  # 47 h after the first bet: day 2
            ("b", "2019-02-01 00:00", 1.0, 0.0),
        ]
    )
    a = split.align_time(b)
    assert "bet_time" not in a and "payout_time" not in a
    assert a.groupby("player_id")["t_rel"].min().eq(pd.Timedelta(0)).all()
    assert a.loc[a["player_id"] == "a", "t_rel_minutes"].tolist() == [0, 15, 47 * 60]
    # Same player-relative days as the calendar-based index
    assert a["day"].tolist() == index_bets(b, 60)["day"].tolist()
    assert a.loc[a["player_id"] == "a", "active_day"].tolist() == [1, 1, 2]


def test_landmarks_follow_active_days_and_split_before_from_after():
    players, aligned, lm, _ = prepared(
        [
            ("p", "2019-01-01 10:00", 0.1, 0.0),  # day 1
            ("p", "2019-01-02 11:00", 0.1, 0.0),  # day 2
            ("p", "2019-01-09 12:00", 0.1, 0.0),  # day 9
            ("z", "2019-03-01 00:00", 0.1, 0.0),  # extends the data end
        ],
        ks=[1, 2, 3],
        horizons=[7],
    )
    p = lm[lm["player_id"] == "p"].set_index("k")
    assert p["landmark_day"].tolist() == [1, 2, 9]
    assert p["h7__complete"].all()

    row = lm[(lm["player_id"] == "p") & (lm["k"] == 2)]
    assert split.bets_after(row, aligned, 7)["day"].tolist() == [9]  # days 3-9
    assert split.bets_before(row, aligned)["day"].tolist() == [1, 2]


def test_window_triggers_use_only_the_label_window():
    players, aligned, lm, indexed = prepared(
        [
            # a: £600 loss on day 1 (before the k=1 landmark), small bet on day 3
            ("a", "2019-01-01 10:00", 6.0, 0.0),
            ("a", "2019-01-03 10:00", 0.1, 0.1),
            # b: small bet on day 1, £600 loss on day 5 (inside days 2-8)
            ("b", "2019-01-01 10:00", 0.1, 0.1),
            ("b", "2019-01-05 10:00", 6.0, 0.0),
            # c: starts 2 days before the data ends, so its 7-day window is cut off
            ("c", "2019-01-28 10:00", 0.1, 0.0),
            ("c", "2019-01-30 10:00", 0.1, 0.0),
        ],
        ks=[1],
        horizons=[7],
    )
    t = split.window_triggers(lm, indexed, 7, THRESHOLDS).join(lm[["player_id"]]).set_index("player_id")
    assert not t.loc["a", "h7__t3"] and t.loc["a", "h7__returned"]
    assert t.loc["b", "h7__t3"]
    assert t.loc[["c"]].isna().all(axis=None)


def test_left_censored_only_near_the_data_start():
    b = bets([("early", "2019-01-01 10:00", 0.1, 0.0), ("late", "2019-02-15 10:00", 0.1, 0.0)])
    players = split.player_table(b, THRESHOLDS, 60, left_censor_days=30)
    assert players.loc["early", "left_censored"] and not players.loc["late", "left_censored"]


def test_truncate_recent_cuts_from_each_players_own_last_bet():
    aligned = split.align_time(
        bets(
            [
                ("long", "2019-01-01 00:00", 0.1, 0.0),
                ("long", "2019-01-11 00:00", 0.1, 0.0),
                ("long", "2019-02-20 00:00", 0.1, 0.0),  # last bet, day 50
                ("short", "2019-01-01 00:00", 0.1, 0.0),
                ("short", "2019-01-06 00:00", 0.1, 0.0),  # active for 5 days only
            ]
        )
    )
    kept = split.truncate_recent(aligned, 30)
    assert kept["t_rel"].dt.days.tolist() == [0, 10]  # up to day 50 - 30
    assert set(kept["player_id"]) == {"long"}


def test_stratify_key_merges_rare_patterns():
    patterns = ["00000"] * 20 + ["10110"] * 6 + ["10000"] * 3 + ["01000"] * 3 + ["11110"] * 3 + ["11111"] * 2
    t = pd.DataFrame([[c == "1" for c in p] for p in patterns], columns=["t1", "t2", "t3", "t4", "t5"])
    key = split.stratify_key(t, min_group=5)
    assert key.value_counts().to_dict() == {"00000": 20, "10110": 6, "n1": 6, "any": 5}


def test_assign_splits_is_stratified_deterministic_and_disjoint():
    key = pd.Series(["pos"] * 20 + ["neg"] * 80, index=[f"p{i:03d}" for i in range(100)])
    a = split.assign_splits(key, test_size=0.2, n_splits=5, seed=1)
    assert a.equals(split.assign_splits(key, test_size=0.2, n_splits=5, seed=1))
    test = a["set"] == "test"
    assert test.sum() == 20 and (key[test] == "pos").sum() == 4
    assert (a.loc[test, "fold"] == -1).all()
    assert sorted(a.loc[~test, "fold"].unique()) == [0, 1, 2, 3, 4]
    per_fold = key[~test].eq("pos").groupby(a.loc[~test, "fold"]).sum()
    assert per_fold.between(3, 4).all()


def test_rule_labels_keep_na_rows_na():
    t = pd.DataFrame(
        {"t1": [True, pd.NA], "t2": [True, pd.NA], "t3": [True, pd.NA], "t4": [True, pd.NA], "t5": [False, pd.NA]},
        dtype="boolean",
    )
    labels = split.rule_labels(t)
    assert labels.iloc[0]["t3 and t2"] and labels.iloc[0]["any rule"] and labels.iloc[0]["any trigger"]
    assert not labels.iloc[0]["all of t1, t2, t3, t5"]
    assert labels.iloc[1].isna().all()


def test_label_window_ignores_bets_before_the_landmark():
    h = 7
    rows = [
        ("a", "2019-01-01 10:00", 6.0, 0.0),
        ("a", "2019-01-01 10:30", 2.0, 0.0),
        ("a", "2019-01-04 10:00", 6.0, 0.0),
        ("b", "2019-01-01 09:00", 0.1, 0.0),
        ("b", "2019-01-03 09:00", 0.1, 0.0),
        ("z", "2019-02-20 00:00", 0.1, 0.0),
    ]
    players, aligned, lm, indexed = prepared(rows, ks=[1], horizons=[h])
    full = split.window_triggers(lm, indexed, h, THRESHOLDS)
    # Delete every bet up to the landmark day; the label must not change.
    later = indexed[indexed["day"] > indexed["player_id"].map(lm.set_index("player_id")["landmark_day"])]
    assert split.window_triggers(lm, later, h, THRESHOLDS).equals(full)
