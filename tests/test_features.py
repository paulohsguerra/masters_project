"""Unit tests for src/features on small hand-built bet tables."""
import numpy as np
import pandas as pd
import pytest

from src.features import auer_griffiths, player_features, sandor_bako
from src.features.common import (
    aggregate,
    calendar_day_gaps,
    index_bets,
    observed_days,
    select_days,
    slope,
)


def make_bets(rows):
    """rows: (player, 'YYYY-MM-DD HH:MM', bet, payout, win_prob)."""
    df = pd.DataFrame(rows, columns=["player_id", "bet_time", "bet_size", "payout_size", "success_probability"])
    df["bet_time"] = pd.to_datetime(df["bet_time"])
    df["provider"] = "etheroll"
    df["game_type"] = "roll"
    return df


@pytest.fixture
def bets():
    return make_bets(
        [
            # player a: first bet 23:00 on day 1; two sessions on its first 24 h
            ("a", "2019-01-01 23:00", 1.0, 0.0, 0.5),
            ("a", "2019-01-01 23:10", 2.0, 4.0, 0.5),  # 10 min gap: same session
            ("a", "2019-01-02 01:00", 1.0, 0.0, 0.9),  # 110 min gap: new session, same 24 h
            ("a", "2019-01-04 23:30", 3.0, 0.0, 0.2),  # player-relative day 4
            ("b", "2019-01-03 12:00", 5.0, 0.0, 0.5),
            ("c", "2019-03-30 12:00", 1.0, 2.0, 0.5),  # data ends shortly after
            ("c", "2019-03-31 12:00", 1.0, 0.0, 0.5),
        ]
    )


def test_index_bets_days_and_sessions(bets):
    df = index_bets(bets, session_gap_minutes=30)
    a = df[df.player_id == "a"]
    assert a["day"].tolist() == [1, 1, 1, 4]
    assert a["session"].tolist() == [0, 0, 1, 2]
    assert a["net_loss"].tolist() == [1.0, -2.0, 1.0, 3.0]


def test_games_are_provider_specific():
    bets = make_bets([("p", "2019-01-01 10:00", 1.0, 0.0, 0.5)] * 3)
    bets["provider"] = ["etheroll", "dice2win", "fck"]
    bets["game_type"] = ["roll", "roll", None]
    out = aggregate(index_bets(bets, session_gap_minutes=30))
    assert out.loc["p", "n_games"] == 3 and out.loc["p", "n_providers"] == 3


def test_calendar_days_differ_from_player_relative(bets):
    df = index_bets(bets, session_gap_minutes=30, day_definition="calendar")
    assert df[df.player_id == "a"]["day"].tolist() == [1, 1, 2, 4]


def test_aggregate(bets):
    out = aggregate(index_bets(bets, session_gap_minutes=30))
    a = out.loc["a"]
    assert a.n_bets == 4 and a.active_days == 2 and a.n_sessions == 3
    assert a.total_wagered == 7.0 and a.max_bet == 3.0
    assert a.range_win_prob == pytest.approx(0.7)
    assert a.bets_per_active_day == 2.0


def test_calendar_day_gaps(bets):
    gaps = calendar_day_gaps(index_bets(bets, session_gap_minutes=30))
    # a plays on Jan 1, 2, 4 -> gaps 1, 2
    assert gaps.loc["a", "day_gap_mean"] == pytest.approx(1.5)
    assert gaps.loc["a", "day_gap_sd"] == pytest.approx(0.5)
    assert np.isnan(gaps.loc["b", "day_gap_mean"])  # one gambling day: undefined


def test_observed_days_censoring(bets):
    obs = observed_days(index_bets(bets, session_gap_minutes=30))
    assert obs.loc["c"] == 1  # first bet 2019-03-30 12:00, data ends 2019-03-31 12:00
    assert obs.loc["a"] > 80


def test_slope():
    assert slope(np.array([0.0, 1.0, 2.0])) == pytest.approx(1.0)
    assert np.isnan(slope(np.array([5.0])))


def test_project_windows_do_not_leak(bets):
    indexed = index_bets(bets, session_gap_minutes=30)
    cfg = {"windows": {"observation": [1, 3], "outcome": [4, 10]}}
    table, _ = player_features.build(indexed, cfg)
    a = table.set_index("player_id").loc["a"]
    assert a["observation__n_bets"] == 3  # day-4 bet excluded
    assert a["outcome__n_bets"] == 1
    assert a["observation__prop_active_days"] == pytest.approx(1 / 3)
    b = table.set_index("player_id").loc["b"]
    assert b["outcome__n_bets"] == 0 and np.isnan(b["outcome__mean_bet"])
    c = table.set_index("player_id").loc["c"]
    assert not c["outcome__complete"]


def test_chasing_within_session(bets):
    indexed = index_bets(bets, session_gap_minutes=30)
    out = player_features.chasing(select_days(indexed, 1, 3))
    # a session 0: bet 1 lost -> bet 2 is larger
    assert out.loc["a", "stake_up_after_loss"] == 1.0


SB_CFG = {
    "sample_days": 21,
    "samples": {"A": "2019-01-01"},
    "min_bets": 3,
    "drop_last_bet": True,
    "session_gap_seconds": 3600,
    "day_index": "active_rank",
    "entry_cutoff_days_before_end": 10,
    "observation_days": 3,
    "outcome_last_day": 10,
    "prediction_fill": {
        "ngames": 0, "session": 0, "pwin_median": 50, "pwin_width": 0,
        "bet_max_log10": -4, "bet_mean_log10": -4, "payout_total": 0,
    },
}


@pytest.fixture
def sb_bets():
    return make_bets(
        [
            # x: active dates Jan 1, 2, 5, 6, 8 -> active-day ranks 1..5
            ("x", "2019-01-01 10:00", 1.0, 2.0, 0.5),
            ("x", "2019-01-01 10:05", 1.0, 0.0, 0.5),
            ("x", "2019-01-01 12:00", 1.0, 0.0, 0.5),
            ("x", "2019-01-02 10:00", 0.1, 0.0, 0.5),
            ("x", "2019-01-05 10:00", 1.0, 0.0, 0.5),
            ("x", "2019-01-06 10:00", 1.0, 0.0, 0.2),
            ("x", "2019-01-08 10:00", 1.0, 0.0, 0.8),
            ("x", "2019-01-08 10:10", 9.0, 0.0, 0.8),  # last bet: dropped
            ("y", "2019-01-01 10:00", 1.0, 0.0, 0.5),  # only 2 bets: excluded
            ("y", "2019-01-03 10:00", 1.0, 0.0, 0.5),
            ("v", "2019-01-02 10:00", 1.0, 0.0, 0.5),  # one active day after drop
            ("v", "2019-01-02 10:01", 1.0, 0.0, 0.5),
            ("v", "2019-01-02 10:02", 1.0, 0.0, 0.5),
            ("z", "2019-01-15 10:00", 1.0, 0.0, 0.5),  # first bet on day 15: excluded
            ("z", "2019-01-20 10:00", 1.0, 0.0, 0.5),
            ("z", "2019-01-21 10:00", 1.0, 0.0, 0.5),  # last sample date
            ("z", "2019-01-21 11:00", 1.0, 0.0, 0.5),
            ("x", "2019-01-22 10:00", 1.0, 0.0, 0.5),  # outside the 21-day sample
        ]
    )


def test_sandor_bako_cohort_rules(sb_bets):
    table, report = sandor_bako.build_sample(sb_bets, pd.Timestamp("2019-01-01"), SB_CFG)
    t = table.set_index("player_id")
    assert sorted(t.index) == ["v", "x"]
    # Table 1 "users" counts after min_bets (y gone); z then fails the entry rule
    assert report["users"] == 3 and report["cohort_n"] == 2
    assert t.loc["x", "label_stay"] and not t.loc["v", "label_stay"]


def test_sandor_bako_features(sb_bets):
    table, _ = sandor_bako.build_sample(sb_bets, pd.Timestamp("2019-01-01"), SB_CFG)
    x = table.set_index("player_id").loc["x"]
    # outcome = active days 4-5 (Jan 6, Jan 8 first bet); the 9.0 bet was dropped
    assert x.ndays == 2 and x.ngames == pytest.approx(np.log10(2))
    assert x.bet_max_log10 == 0.0
    assert x.session_per_day == pytest.approx(1.0)  # one break (Jan 6 -> 8) + 1, / 2 days
    assert x.pwin_width == pytest.approx(60.0)
    # observation day 1: three bets, one >1 h forward gap inside the day and one
    # to the next day -> 2 breaks + 1 = 3 sessions (the code's counting)
    assert x.ngames_1 == pytest.approx(np.log10(3)) and x.session_1 == 3
    assert x.payout_total_1 == pytest.approx(-1.0)
    assert x.delta_bet_mean_log10_2 == pytest.approx(-1.0)
    v = table.set_index("player_id").loc["v"]
    assert v.ngames_2 == 0 and v.bet_mean_log10_2 == -4 and np.isnan(v.delta_ngames_2)
    assert np.isnan(v.ndays)


def test_sandor_bako_calendar_days(sb_bets):
    cfg = SB_CFG | {"day_index": "calendar"}
    table, _ = sandor_bako.build_sample(sb_bets, pd.Timestamp("2019-01-01"), cfg)
    x = table.set_index("player_id").loc["x"]
    # calendar days 4-10 = Jan 4-10 -> Jan 5, 6, 8
    assert x.ndays == 3 and x.ngames_3 == 0


def test_auer_griffiths_cohort_and_inactivity():
    bets = make_bets(
        [
            ("old", "2018-12-01 10:00", 1.0, 0.0, 0.5),
            ("old", "2019-01-05 10:00", 1.0, 0.0, 0.5),
            ("old", "2019-01-07 10:00", 2.0, 0.0, 0.5),
            ("new", "2019-02-01 10:00", 1.0, 0.0, 0.5),
            ("new", "2019-05-01 10:00", 1.0, 0.0, 0.5),
        ]
    )
    cfg = {
        "cluster_window": ["2019-01-01", "2019-04-01"],
        "stability_window": ["2019-04-01", "2019-07-01"],
        "require_first_bet_before_window": True,
    }
    table, report = auer_griffiths.build(bets, cfg, session_gap_minutes=30)
    assert report["players_with_bet_in_cluster_window"] == 2
    assert report["cohort_players"] == 1  # "new" first bet inside the window
    cl = table[(table.period == "cluster")].set_index("player_id").loc["old"]
    assert cl.active_days == 2 and cl.day_gap_mean == 2.0
    st = table[(table.period == "stability")].set_index("player_id").loc["old"]
    assert st.inactive

    cfg["require_first_bet_before_window"] = False
    _, report = auer_griffiths.build(bets, cfg, session_gap_minutes=30)
    assert report["cohort_players"] == 2
