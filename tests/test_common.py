"""Unit tests for src/features/common on a small hand-built bet table."""
import pandas as pd

from src.features.common import index_bets


def test_index_bets_days_and_sessions():
    bets = pd.DataFrame(
        {
            "player_id": ["a", "a", "a", "a", "b"],
            "bet_time": pd.to_datetime(
                [
                    "2019-01-01 23:00",  # a's first bet: day 1 runs to 23:00 on Jan 2
                    "2019-01-01 23:10",  # 10 min gap: same session
                    "2019-01-02 01:00",  # 110 min gap: new session, same 24 h
                    "2019-01-04 23:30",  # 72.5 h after the first bet: day 4
                    "2019-01-03 12:00",
                ]
            ),
        }
    )
    df = index_bets(bets.iloc[::-1], session_gap_minutes=30)  # sorts by player and time
    a = df[df.player_id == "a"]
    assert a["day"].tolist() == [1, 1, 1, 4]
    assert a["session"].tolist() == [0, 0, 1, 2]
    assert (a["first_bet_time"] == pd.Timestamp("2019-01-01 23:00")).all()
    assert df.loc[df.player_id == "b", ["day", "session"]].iloc[0].tolist() == [1, 0]
