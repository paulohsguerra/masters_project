"""The project's own player-level features (Objective 1).

Window design (all values in ``config/features.yaml`` under ``project``):

* Days are 24-hour periods from each player's first bet (``common.index_bets``).
* Each named window is a fixed range of player-relative days, e.g.
  ``observation: [1, 3]`` and ``outcome: [4, 10]``. The defaults mirror
  Sándor & Bakó (2024) [#14], who cluster on days 4-10 and predict from earlier
  days, so results stay comparable with that baseline.
* Features for a window only use bets inside it, so a classifier fed the
  ``observation`` block never sees bets from the ``outcome`` block.
* Inside each window, behaviour is also summarised day by day (inactive days =
  0) to give trajectory features: escalation slopes and frequency variability.
* ``observed_days`` / ``<window>__complete`` flag players whose window runs past
  the end of the dataset (right-censoring): their zeros mean "not observed".

Columns are ``<window>__<feature>``. Activity counts are 0 for players with no
bets in a window; ratios and bet statistics are NaN there (undefined, not zero).

Feature groups and the references they follow:
* volume and intensity: n_bets, active_days, prop_active_days, n_sessions,
  bets_per_active_day, sessions_per_active_day, total_wagered,
  wagered_per_active_day, net_loss, pct_loss  (#5 spend and time; #12; #14)
* stake level and variability: mean_bet, median_bet, sd_bet, cv_bet, max_bet
  (#5 "erratic betting patterns"; #12 "bet variability")
* risk taking: median_win_prob, range_win_prob  (#5 "higher risk products";
  #14)
* breadth: n_games, n_providers  (#11 number of activities; #12)
* trajectory: daily_bets_cv, wagered_slope, bets_slope, active_day_slope
  (#5 "escalation"; #12 "increase in play frequency", "trend consistency")
* chasing proxy: stake_up_after_loss, stake_up_after_win  (#5 "chasing losses",
  "big win"). Experimental: a bet's outcome may settle after the next bet is
  placed, and payout matching is imperfect (Scholten et al. 2020), so treat as
  a noisy marker.
"""
from __future__ import annotations

import pandas as pd

from src.features.common import aggregate, daily_series, observed_days, select_days, slope

COUNT_COLUMNS = ["n_bets", "active_days", "n_sessions", "total_wagered", "net_loss"]


def trajectory(window: pd.DataFrame, first_day: int, last_day: int) -> pd.DataFrame:
    daily = daily_series(window, first_day, last_day)
    by_player = daily.groupby(level="player_id", sort=False)

    bets_mean = by_player["bets"].mean()
    out = pd.DataFrame(
        {
            "daily_bets_cv": by_player["bets"].std(ddof=0) / bets_mean,
            "wagered_slope": by_player["wagered"].agg(lambda s: slope(s.to_numpy())),
            "bets_slope": by_player["bets"].agg(lambda s: slope(s.to_numpy())),
            "active_day_slope": by_player["bets"].agg(
                lambda s: slope((s.to_numpy() > 0).astype(float))
            ),
        }
    )
    return out


def chasing(window: pd.DataFrame) -> pd.DataFrame:
    """Share of next bets (same session) with a higher stake, after a loss vs a win."""
    w = window[["player_id", "session", "bet_size", "payout_size"]]
    prev = w.groupby(["player_id", "session"], sort=False).shift(1)
    has_prev = prev["bet_size"].notna()
    lost = prev["payout_size"] < prev["bet_size"]
    up = w["bet_size"] > prev["bet_size"]

    frame = pd.DataFrame(
        {
            "player_id": w["player_id"],
            "after_loss": has_prev & lost,
            "after_win": has_prev & ~lost,
            "up": up,
        }
    )
    loss = frame.loc[frame["after_loss"]].groupby("player_id", sort=False)["up"].mean()
    win = frame.loc[frame["after_win"]].groupby("player_id", sort=False)["up"].mean()
    return pd.DataFrame({"stake_up_after_loss": loss, "stake_up_after_win": win})


def window_block(indexed: pd.DataFrame, name: str, first_day: int, last_day: int) -> pd.DataFrame:
    window = select_days(indexed, first_day, last_day)
    feats = aggregate(window).join(trajectory(window, first_day, last_day)).join(chasing(window))
    feats["prop_active_days"] = feats["active_days"] / (last_day - first_day + 1)
    return feats.add_prefix(f"{name}__")


def build(indexed: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """One row per player: per-window feature blocks plus censoring flags."""
    players = pd.Index(indexed["player_id"].unique(), name="player_id")
    first = indexed.groupby("player_id", sort=False)["first_bet_time"].first()
    obs_days = observed_days(indexed)

    table = pd.DataFrame(
        {
            "first_bet_time": first,
            "observed_days": obs_days,
            "total_bets_all_time": indexed.groupby("player_id", sort=False).size(),
        }
    ).reindex(players)

    report = {"windows": {}}
    for name, (first_day, last_day) in cfg["windows"].items():
        block = window_block(indexed, name, first_day, last_day).reindex(players)
        for col in COUNT_COLUMNS + ["prop_active_days"]:
            block[f"{name}__{col}"] = block[f"{name}__{col}"].fillna(0)
        block[f"{name}__complete"] = obs_days.reindex(players) >= last_day
        table = table.join(block)
        report["windows"][name] = {
            "days": [first_day, last_day],
            "players_active": int((block[f"{name}__n_bets"] > 0).sum()),
            "players_complete": int(block[f"{name}__complete"].sum()),
        }

    report["players"] = int(len(table))
    report["n_columns"] = int(table.shape[1])
    return table.reset_index(), report
