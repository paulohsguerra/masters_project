"""Shared building blocks for player-level feature engineering.

Every feature set in ``src/features/`` (the project's own, and the replications
of Auer & Griffiths 2024 [#3] and Sándor & Bakó 2024 [#14]) is built from the
same three steps, so window and session choices stay identical across them:

1. ``index_bets``      — sort bets, attach each player's first-bet time, a
                         1-based player-relative day index, and session ids.
2. ``select_*``        — cut a window (player-relative days or calendar dates).
3. ``aggregate``       — collapse the window to one row per player.

Time is always ``bet_time``. ``payout_time`` is not used: the authors' bet-payout
matching is imperfect (Scholten et al. 2020, p.15) and ~16% of cleaned rows have
a payout timestamp *before* the bet.

Days are 24-hour periods counted from each player's first bet in the cleaned
data (day 1 = the first 24 h), unless ``day_definition='calendar'``, in which
case day 1 is the UTC calendar date of the first bet. Ethereum timestamps are
UTC and players have no known location, so no local-time conversion is made.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.eth_gbp import add_gbp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "features.yaml"
CLEAN_BETS = PROJECT_ROOT / "data" / "interim" / "clean_bets.parquet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DAY = pd.Timedelta(days=1)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_bets(path: Path = CLEAN_BETS, gbp: bool = False) -> pd.DataFrame:
    """Cleaned bets (``src/data/clean.py`` output) with the columns features use.

    ``gbp=True`` adds ``eth_gbp``, ``bet_size_gbp``, ``payout_size_gbp`` and
    ``net_loss_gbp`` at each bet's daily ETH/GBP rate (``src/data/eth_gbp.py``),
    for money thresholds set in pounds. The features themselves stay in ETH.
    """
    cols = [
        "player_id",
        "provider",
        "game_type",
        "bet_size",
        "payout_size",
        "success_probability",
        "bet_time",
    ]
    bets = pd.read_parquet(path, columns=cols)
    return add_gbp(bets) if gbp else bets


def index_bets(
    bets: pd.DataFrame,
    session_gap_minutes: float,
    day_definition: str = "player_relative",
) -> pd.DataFrame:
    """Sort bets and add ``first_bet_time``, ``day``, ``session`` and ``net_loss``.

    ``session`` is a per-player counter (0, 1, ...) that increments whenever the
    gap since the player's previous bet exceeds ``session_gap_minutes``.
    """
    if day_definition not in {"player_relative", "calendar"}:
        raise ValueError("day_definition must be 'player_relative' or 'calendar'")

    df = bets.sort_values(["player_id", "bet_time"], kind="stable").reset_index(drop=True)
    first = df.groupby("player_id", sort=False)["bet_time"].transform("min")
    df["first_bet_time"] = first

    if day_definition == "player_relative":
        df["day"] = ((df["bet_time"] - first) // DAY).astype("int64") + 1
    else:
        df["day"] = (
            (df["bet_time"].dt.normalize() - first.dt.normalize()) // DAY
        ).astype("int64") + 1

    gap = df.groupby("player_id", sort=False)["bet_time"].diff()
    new_session = gap.isna() | (gap > pd.Timedelta(minutes=session_gap_minutes))
    df["session"] = new_session.astype("int64").groupby(df["player_id"], sort=False).cumsum() - 1

    df["net_loss"] = df["bet_size"] - df["payout_size"]
    # A game is provider + game type ("roll" exists at both Dice2Win and
    # Etheroll). 31,120 FCK bets have no game type; they count as one game.
    df["game"] = (
        df["provider"].astype("string") + ":" + df["game_type"].astype("string").fillna("unknown")
    )
    return df


def select_days(df: pd.DataFrame, first_day: int, last_day: int) -> pd.DataFrame:
    """Bets on player-relative days ``first_day``..``last_day`` (inclusive)."""
    return df.loc[df["day"].between(first_day, last_day)]


def select_dates(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Bets with ``start <= bet_time < end`` (calendar window)."""
    t = df["bet_time"]
    return df.loc[(t >= pd.Timestamp(start)) & (t < pd.Timestamp(end))]


def observed_days(df: pd.DataFrame) -> pd.Series:
    """Per player, how many full player-relative days the data can show.

    The data ends at the last bet in the dataset, so a player who started close
    to the end is *censored*: a window reaching past this point is incomplete,
    and zero activity there means "not observed", not "stopped gambling".
    """
    data_end = df["bet_time"].max()
    first = df.groupby("player_id", sort=False)["first_bet_time"].first()
    return ((data_end - first) // DAY).astype("int64")


def calendar_day_gaps(window: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD (population, ddof=0) of the gap in days between consecutive
    calendar gambling days. Undefined (NaN) for players with one gambling day.
    """
    days = (
        window.assign(cal_day=window["bet_time"].dt.normalize())
        .drop_duplicates(["player_id", "cal_day"])[["player_id", "cal_day"]]
    )
    gaps = days.groupby("player_id", sort=False)["cal_day"].diff() / DAY
    g = gaps.groupby(days["player_id"], sort=False)
    return pd.DataFrame({"day_gap_mean": g.mean(), "day_gap_sd": g.std(ddof=0)})


def aggregate(window: pd.DataFrame) -> pd.DataFrame:
    """Collapse a window of indexed bets to one row per player.

    Counts and money are in ETH. Players with no bets in the window are absent;
    callers reindex and fill counts with 0 where "no activity" is meaningful.
    """
    g = window.groupby("player_id", sort=False)
    out = pd.DataFrame(
        {
            "n_bets": g.size(),
            "active_days": g["day"].nunique(),
            "n_sessions": g["session"].nunique(),
            "total_wagered": g["bet_size"].sum(),
            "mean_bet": g["bet_size"].mean(),
            "median_bet": g["bet_size"].median(),
            "sd_bet": g["bet_size"].std(ddof=0),
            "max_bet": g["bet_size"].max(),
            "total_payout": g["payout_size"].sum(),
            "net_loss": g["net_loss"].sum(),
            "median_win_prob": g["success_probability"].median(),
            "range_win_prob": g["success_probability"].max() - g["success_probability"].min(),
            "n_games": g["game"].nunique(),
            "n_providers": g["provider"].nunique(),
        }
    )
    out["bets_per_active_day"] = out["n_bets"] / out["active_days"]
    out["sessions_per_active_day"] = out["n_sessions"] / out["active_days"]
    out["wagered_per_active_day"] = out["total_wagered"] / out["active_days"]
    out["cv_bet"] = out["sd_bet"] / out["mean_bet"]
    out["pct_loss"] = out["net_loss"] / out["total_wagered"]
    return out


def daily_series(window: pd.DataFrame, first_day: int, last_day: int) -> pd.DataFrame:
    """Per player x player-relative day: bets and ETH wagered, zero-filled.

    Rows exist for every day in ``first_day..last_day`` for every player present
    in ``window``, so inactive days count as 0 rather than being dropped.
    """
    daily = (
        window.groupby(["player_id", "day"], sort=False)
        .agg(bets=("bet_size", "size"), wagered=("bet_size", "sum"))
    )
    players = window["player_id"].unique()
    full = pd.MultiIndex.from_product(
        [players, np.arange(first_day, last_day + 1)], names=["player_id", "day"]
    )
    return daily.reindex(full, fill_value=0)


def slope(y: np.ndarray) -> float:
    """OLS slope of ``y`` against 0..n-1 (units of y per step)."""
    x = np.arange(len(y), dtype=float)
    x -= x.mean()
    denom = (x**2).sum()
    return float((x * (y - y.mean())).sum() / denom) if denom else np.nan
