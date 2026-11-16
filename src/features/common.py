"""Shared paths, config loading and the session index every stage uses.

Time is always ``bet_time``. ``payout_time`` is not used: the authors' bet-payout
matching is imperfect (Scholten et al. 2020, p.15) and ~16% of cleaned rows have
a payout timestamp *before* the bet.

Ethereum timestamps are UTC and players have no known location, so no
local-time conversion is made.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "features.yaml"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DAY = pd.Timedelta(days=1)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def index_bets(bets: pd.DataFrame, session_gap_minutes: float) -> pd.DataFrame:
    """Sort bets and add ``first_bet_time``, ``day`` and ``session``.

    ``day`` counts 24-hour periods from the player's first bet (day 1 = the
    first 24 h); T2 counts hours per such day. ``session`` is a per-player
    counter (0, 1, ...) that increments whenever the gap since the player's
    previous bet exceeds ``session_gap_minutes``.
    """
    df = bets.sort_values(["player_id", "bet_time"], kind="stable").reset_index(drop=True)
    first = df.groupby("player_id", sort=False)["bet_time"].transform("min")
    df["first_bet_time"] = first
    df["day"] = ((df["bet_time"] - first) // DAY).astype("int64") + 1

    gap = df.groupby("player_id", sort=False)["bet_time"].diff()
    new_session = gap.isna() | (gap > pd.Timedelta(minutes=session_gap_minutes))
    df["session"] = new_session.astype("int64").groupby(df["player_id"], sort=False).cumsum() - 1
    return df
