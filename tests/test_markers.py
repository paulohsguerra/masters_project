"""Unit tests for src/labelling/markers on small hand-built bet tables."""
import pandas as pd
import pytest

from src.data.eth_gbp import add_gbp
from src.features.common import index_bets
from src.labelling import markers

CFG = {
    "thresholds": {
        "long_session_minutes": 60,
        "daily_active_hours": 6,
        "extreme_loss_gbp_30d": 500,
        "heavy_loss_gbp_30d": 150,
        "net_loss_gbp_30d_sensitivity": [1000],
        "top_wagered_percentile": 50,
        "many_activities": 7,
    },
    "cohort_min_bets": 3,
}


def indexed(rows, gbp_per_eth=100.0):
    """rows: (player, 'YYYY-MM-DD HH:MM', bet, payout). One flat ETH/GBP rate."""
    df = pd.DataFrame(rows, columns=["player_id", "bet_time", "bet_size", "payout_size"])
    df["bet_time"] = pd.to_datetime(df["bet_time"])
    df["provider"] = "etheroll"
    df["game_type"] = "roll"
    df["success_probability"] = 0.5
    days = pd.date_range(df["bet_time"].min().normalize(), df["bet_time"].max(), freq="D")
    gbp = add_gbp(df, pd.Series(gbp_per_eth, index=days))
    return index_bets(gbp, session_gap_minutes=60)


@pytest.fixture
def bets():
    return indexed(
        [
            # a: one 90-min session; 7 h of play across a day boundary; loses
            # £300 twice exactly 30 days apart
            ("a", "2019-01-01 10:00", 3.0, 0.0),
            ("a", "2019-01-01 10:45", 0.1, 0.1),
            ("a", "2019-01-01 11:30", 0.1, 0.1),
            ("a", "2019-01-31 10:00", 3.0, 0.0),
            # b: short sessions only, a £600 loss inside 30 days
            ("b", "2019-01-01 10:00", 4.0, 0.0),
            ("b", "2019-01-20 10:00", 2.0, 0.0),
            # c: one bet
            ("c", "2019-01-01 10:00", 0.1, 0.0),
        ]
    )


def test_sessions_and_long_session_marker(bets):
    q = markers.quantities(bets, long_session_minutes=60)
    assert q.loc["a", "n_sessions"] == 2 and q.loc["a", "n_long_sessions"] == 1
    assert q.loc["a", "max_session_hours"] == pytest.approx(1.5)
    assert q.loc["c", "max_session_hours"] == 0  # one-bet session lasts 0


def test_daily_active_hours_credit_the_earlier_bets_day():
    df = indexed(
        [
            # player-relative day 1 starts 18:00; bets every 50 min until 02:20
            ("p", f"2019-01-01 {h:02d}:{m:02d}", 0.1, 0.0)
            for h, m in [(18, 0), (18, 50), (19, 40), (20, 30), (21, 20), (22, 10), (23, 0), (23, 50)]
        ]
        + [("p", "2019-01-02 00:40", 0.1, 0.0), ("p", "2019-01-02 18:30", 0.1, 0.0)]
    )
    hours = markers.daily_active_hours(df)
    assert hours.loc[("p", 1)] == pytest.approx(8 * 50 / 60)  # incl. the gap into 00:40
    assert hours.loc[("p", 2)] == 0  # 18:30 next day: new session, single bet


def test_rolling_30_day_window_excludes_its_start(bets):
    q = markers.quantities(bets, long_session_minutes=60)
    # a: £300 on Jan 1 10:00 and Jan 31 10:00 -> window (Jan 1 10:00, Jan 31 10:00]
    assert q.loc["a", "max_net_loss_gbp_30d"] == pytest.approx(300.0)
    # ...but both losses fall in January, so the calendar-month reading differs
    assert q.loc["a", "max_net_loss_gbp_month"] == pytest.approx(600.0)
    assert q.loc["b", "max_net_loss_gbp_30d"] == pytest.approx(600.0)


def test_flags_and_rules(bets):
    table, report = markers.build(bets, CFG)
    t = table.set_index("player_id")
    assert t.loc["a", "t1"] and not t.loc["b", "t1"]
    # a loses at most £300 in 30 days, b £600: both heavy (t4), only b extreme (t3)
    assert t.loc["b", "t3"] and not t.loc["a", "t3"]
    assert t.loc["a", "t4"] and t.loc["b", "t4"] and not t.loc["c", "t4"]
    # total wagered a 6.2, b 6.0, c 0.1: median 6.0, strictly above -> a only
    assert t.loc["a", "t5"] and not t.loc["b", "t5"]
    assert t.loc["a", "n_markers"] == 3 and t.loc["b", "n_markers"] == 2
    assert t.loc["c", "n_markers"] == 0
    assert report["markers"]["t3"]["all"]["players"] == 1
    assert report["markers"]["t4"]["all"]["players"] == 2
    assert report["rules"]["t3 and t2"]["all"]["players"] == 0
    assert report["no_marker"]["all"]["players"] == 1
    assert report["cohort_players"] == 1  # a has >= 3 bets
    assert report["t3_t4_net_loss"]["levels"]["gbp_1000"]["rolling_30d"]["all"]["players"] == 0


def test_loss_triggers_include_the_threshold():
    # "£500 lost or more", "£150 lost or more"
    q = pd.DataFrame(
        {
            "n_long_sessions": [0, 0, 0],
            "max_daily_active_hours": [0.0, 0.0, 0.0],
            "max_net_loss_gbp_30d": [500.0, 499.99, 150.0],
            "total_wagered": [1.0, 2.0, 3.0],
        },
        index=["x", "y", "z"],
    )
    f = markers.flags(q, CFG["thresholds"])
    assert f["t3"].tolist() == [True, False, False]
    assert f["t4"].tolist() == [True, True, True]


def test_t2_marker():
    df = indexed([("p", f"2019-01-01 {h:02d}:00", 0.1, 0.0) for h in range(8, 16)])  # 7 h
    q = markers.quantities(df, long_session_minutes=60)
    f = markers.flags(q, CFG["thresholds"])
    assert q.loc["p", "max_daily_active_hours"] == pytest.approx(7.0)
    assert f.loc["p", "t2"]


def test_t5_uses_a_cutoff_fitted_elsewhere():
    q = pd.DataFrame(
        {
            "n_long_sessions": [0, 0, 0],
            "max_daily_active_hours": [0.0, 0.0, 0.0],
            "max_net_loss_gbp_30d": [0.0, 0.0, 0.0],
            "total_wagered": [1.0, 2.0, 3.0],
        },
        index=["x", "y", "z"],
    )
    assert markers.flags(q, CFG["thresholds"])["t5"].tolist() == [False, False, True]  # median of q: 2.0
    assert markers.flags(q, CFG["thresholds"], t5_cutoff=0.5)["t5"].tolist() == [True, True, True]


def test_rule_labels_keep_na_rows_na():
    t = pd.DataFrame(
        {"t1": [True, pd.NA], "t2": [True, pd.NA], "t3": [True, pd.NA], "t4": [True, pd.NA], "t5": [False, pd.NA]},
        dtype="boolean",
    )
    labels = markers.rule_labels(t)
    assert labels.iloc[0]["t3 and t2"] and labels.iloc[0]["any rule"] and labels.iloc[0]["any trigger"]
    assert not labels.iloc[0]["all of t1, t2, t3, t5"]
    assert labels.iloc[1].isna().all()
