"""Regulatory threshold triggers and the labelling rule (Objective 1, M2).

Each threshold, its source and why it applies to bet-only data:
``config/regulatory_thresholds.yaml`` and ``references/thresholds.md``.

    t1  long session         any session longer than ``long_session_minutes``
    t2  long time gambling   more than ``daily_active_hours`` of active time in
                             one 24-hour day from the first bet
    t3  extremely heavy loss net loss of ``extreme_loss_gbp_30d`` (GBP) or more
                             in any rolling 30 days
    t4  heavy loss           net loss of ``heavy_loss_gbp_30d`` (GBP) or more in
                             any rolling 30 days

t3 and t4 are the same measure at two levels, so every t3 player is also a t4
player.

The label is ``RULE``: (t4 and t2) or (t3 and t1). Each half pairs a money
trigger with a time trigger (references/thresholds.md §4.1).

Sessions and days come from ``features.common.index_bets``:

* A session runs from its first bet to its last, so a one-bet session lasts 0.
* Active time in a day sums the gaps between consecutive bets of one session.
  Each gap counts toward the day of the earlier bet.
* Money is converted at each bet's daily ETH/GBP rate (``src/data/eth_gbp.py``).

Triggers use every bet they are given. ``src/evaluation/split.py`` passes only
each player's outcome window.
"""
from __future__ import annotations

import pandas as pd

from src.features.common import PROJECT_ROOT

THRESHOLDS_PATH = PROJECT_ROOT / "config" / "regulatory_thresholds.yaml"
MARKERS = ["t1", "t2", "t3", "t4"]
RULE = "(t4 and t2) or (t3 and t1)"


def rule(t: pd.DataFrame) -> pd.Series:
    """``RULE`` on a boolean t1..t4 frame."""
    return (t["t4"] & t["t2"]) | (t["t3"] & t["t1"])


def session_minutes(indexed: pd.DataFrame) -> pd.Series:
    """Length of each player x session, first to last bet, in minutes."""
    g = indexed.groupby(["player_id", "session"], sort=False)["bet_time"]
    return ((g.max() - g.min()).dt.total_seconds() / 60).rename("minutes")


def daily_active_hours(indexed: pd.DataFrame) -> pd.Series:
    """Active hours per player x day: gaps to the next bet of the same session,
    credited to the day of the earlier bet."""
    nxt = indexed.groupby(["player_id", "session"], sort=False)["bet_time"].shift(-1)
    hours = (nxt - indexed["bet_time"]).dt.total_seconds().fillna(0) / 3600
    return hours.groupby([indexed["player_id"], indexed["day"]], sort=False).sum()


def max_rolling_sum(indexed: pd.DataFrame, col: str, days: int = 30) -> pd.Series:
    """Per player, the largest sum of ``col`` over any ``days``-day window.

    Windows end at a bet and cover ``(t - days, t]``; a window's sum only
    changes at a bet, so this is the maximum over every window.
    """
    s = indexed.set_index("bet_time").groupby("player_id", sort=False)[col]
    return s.rolling(f"{days}D").sum().groupby(level=0, sort=False).max()


def quantities(indexed: pd.DataFrame, long_session_minutes: float) -> pd.DataFrame:
    """One row per player: the measured values the triggers threshold."""
    players = pd.Index(indexed["player_id"].unique(), name="player_id")
    minutes = session_minutes(indexed)
    return pd.DataFrame(
        {
            "n_long_sessions": (minutes > long_session_minutes).groupby(level="player_id", sort=False).sum(),
            "max_daily_active_hours": daily_active_hours(indexed).groupby(level=0, sort=False).max(),
            "max_net_loss_gbp_30d": max_rolling_sum(indexed, "net_loss_gbp"),
        }
    ).reindex(players)


def flags(q: pd.DataFrame, t: dict) -> pd.DataFrame:
    """Triggers t1-t4 from ``quantities`` and the ``thresholds`` config block.

    All four are fixed thresholds on one player's own bets.
    """
    loss = q["max_net_loss_gbp_30d"]
    return pd.DataFrame(
        {
            "t1": q["n_long_sessions"] > 0,
            "t2": q["max_daily_active_hours"] > t["daily_active_hours"],
            "t3": loss >= t["extreme_loss_gbp_30d"],
            "t4": loss >= t["heavy_loss_gbp_30d"],
        }
    )


def rule_labels(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """The four triggers and ``rule`` from a t1..t4 block (columns
    ``<prefix>t1``..``<prefix>t4``). A row with any NA trigger gets NA throughout."""
    t = df[[f"{prefix}{m}" for m in MARKERS]].copy()
    t.columns = MARKERS
    na = t.isna().any(axis=1)
    t = t.fillna(False).astype(bool)
    out = t.assign(rule=rule(t)).astype("boolean")
    out[na.to_numpy()] = pd.NA
    return out
