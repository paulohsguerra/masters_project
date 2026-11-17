"""Unit tests for src/evaluation/split on small hand-built bet tables."""
import pandas as pd

from src.data.eth_gbp import add_gbp
from src.evaluation import split
from src.labelling import markers

THRESHOLDS = {
    "long_session_minutes": 60,
    "daily_active_hours": 6,
    "extreme_loss_gbp_30d": 500,
    "heavy_loss_gbp_30d": 150,
}

DESIGN = {
    "seed": 1,
    "test_size": 0.2,
    "sample_days": 21,
    "observation_active_days": [1, 3],
    "outcome_active_days": [4, 10],
    "min_bets": 3,
    "left_censor_days": 0,
    "left_censor_sensitivity_days": [0],
    "activity_tier_edges": [3],
    "min_group": 7,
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


def clocked(rows, design=DESIGN):
    clock = split.player_clock(bets(rows), 60)
    clock["window"] = split.windows(clock, design)
    return clock


def on_dates(player, dates, bet=0.1, payout=0.1):
    """One bet at 10:00 on each of ``dates`` (day numbers in January 2019)."""
    return [(player, f"2019-01-{d:02d} 10:00", bet, payout) for d in dates]


def test_days_are_utc_dates_from_the_first_bet():
    c = clocked(
        [
            ("a", "2019-01-01 23:00", 0.1, 0.0),
            ("a", "2019-01-02 01:00", 0.1, 0.0),  # 2 h later, but the next date
            ("a", "2019-01-05 10:00", 0.1, 0.0),
        ]
    )
    assert c["t_rel"].min() == pd.Timedelta(0)
    assert c["sample_day"].tolist() == [1, 2, 5]
    assert c["active_day"].tolist() == [1, 2, 3]
    assert c["day"].tolist() == [1, 1, 4]  # T2's 24 h day from the first bet


def test_windows_are_active_days_inside_the_21_day_sample():
    c = clocked(on_dates("p", [1, 2, 3, 10, 22]) + on_dates("q", range(1, 12)))
    p = c[c["player_id"] == "p"]
    # The 5th active day (date 22) is past the 21-day sample.
    assert p["window"].tolist() == ["observation"] * 3 + ["outcome", "outside"]
    q = c[c["player_id"] == "q"]
    assert q["window"].tolist() == ["observation"] * 3 + ["outcome"] * 7 + ["outside"]


def test_player_table_cohort_rules():
    rows = (
        on_dates("early", [1, 2, 3, 4])            # first bet on the data start
        + on_dates("two_bets", [5, 6])              # too few bets
        + on_dates("stayer", [10, 11, 12, 13])      # a 4th active day
        + on_dates("leaver", [10, 11, 11, 12])      # 3 active days only
        + on_dates("late", [25, 26, 27])            # sample runs past the data end
        + [("z", "2019-02-05 10:00", 0.1, 0.1)]     # last bet in the data
    )
    t = split.player_table(clocked(rows), DESIGN | {"left_censor_days": 3})
    assert t.loc["early", "eligible"] and t.loc["early", "left_censored"] and not t.loc["early", "cohort"]
    assert not t.loc["two_bets", "eligible"]
    assert t.loc["stayer", "cohort"] and t.loc["stayer", "stayed"]
    assert t.loc["leaver", "cohort"] and not t.loc["leaver", "stayed"]
    assert not t.loc["late", "sample_complete"] and not t.loc["late", "eligible"]


def test_outcome_triggers_use_only_the_outcome_window():
    rows = (
        # a: £600 loss on active day 1, small bets on days 2-4
        [("a", "2019-01-01 10:00", 6.0, 0.0)] + on_dates("a", [2, 3, 4])
        # b: small bets on days 1-3, £600 loss on active day 4
        + on_dates("b", [1, 2, 3]) + [("b", "2019-01-04 10:00", 6.0, 0.0)]
    )
    c = clocked(rows)
    q = split.outcome_quantities(c, pd.Index(["a", "b"]), THRESHOLDS)
    f = markers.flags(q, THRESHOLDS)
    assert not f.loc["a", "t3"] and f.loc["b", "t3"]
    # Deleting the observation bets leaves the outcome quantities unchanged.
    later = c[c["window"] != "observation"]
    pd.testing.assert_frame_equal(split.outcome_quantities(later, pd.Index(["a", "b"]), THRESHOLDS), q)


def test_aligned_bets_carry_no_calendar_times():
    a = split.aligned(clocked(on_dates("p", [1, 2, 3, 4])))
    assert not set(split.CALENDAR) & set(a.columns)
    assert {"t_rel", "sample_day", "active_day", "window"} <= set(a.columns)


def test_activity_tier_and_stratify_key_pool_rare_combinations():
    tier = split.activity_tier(pd.Series([1, 3, 4, 12]), [3])
    assert tier.tolist() == ["1-3", "1-3", "4+", "4+"]
    patterns = ["0000"] * 20 + ["1011"] * 8 + ["1000"] * 4 + ["1111"] * 3
    t = pd.DataFrame([[c == "1" for c in p] for p in patterns], columns=split.FIXED)
    key = split.stratify_key(t, pd.Series("4+", index=t.index), min_group=7)
    assert key.value_counts().to_dict() == {"0000|4+": 20, "1011|4+": 8, "rare": 7}


def test_stratify_key_folds_a_too_small_rare_pool_into_the_nearest_stratum():
    # One 0111 player: too few to pool. 1111 and 0011 are both one trigger away;
    # 0011 is the larger, so it wins the tie. 1000 is three triggers away.
    patterns = ["0000"] * 20 + ["0011"] * 9 + ["1111"] * 8 + ["1000"] * 30 + ["0111"]
    t = pd.DataFrame([[c == "1" for c in p] for p in patterns], columns=split.FIXED)
    key = split.stratify_key(t, pd.Series("4+", index=t.index), min_group=7)
    assert "rare" not in set(key)
    assert key.iloc[-1] == "0011|4+"
    assert key.value_counts()["0011|4+"] == 10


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
