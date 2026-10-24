"""The SVM's inputs: features from each player's observation window (Objective 1).

The observation window is active days 1-3 inside the 21-day sample
(``src/evaluation/split.py``): what a player did before the prediction point.
Every feature uses only those bets, so nothing from the outcome window (the
label) reaches the model. Sessions end after more than ``session_gap_minutes``
without a bet (``config/features.yaml``, as #14 and T1) and are counted inside
the window.

Volume and frequency:
    bets_log10                log10 of bets
    bets_per_day_log10        log10 of bets per active day
    sessions_per_day          sessions per active day
    session_median_min_log10  log10(1 + the median session length in minutes)
Value of bets (GBP, at each bet's daily ETH/GBP rate, like the rules):
    stake_mean_log10          mean of log10 stake
    stake_sd_log10            SD of log10 stake
    stake_max_log10           log10 of the largest stake
Change across the window (0 for players with one active day):
    stake_change_log10        mean log10 stake on the last active day minus the first
    bets_change_log10         log10 bets on the last active day minus the first
Outcome and risk:
    net_loss_slog10           net loss in GBP on a signed log scale, sign(x) log10(1 + |x|)
    pwin_median               median win probability of the bets, %
Chasing (Auer & Griffiths, 2023, metrics 1 and 2; Spearman, per player):
    chase_within              metric 1: within each session with at least
                              ``min_session_bets`` bets and varied stakes, the
                              rank correlation of stake with the bet's place in
                              the session; averaged over the player's sessions.
                              Positive = stakes rise through a session.
    chase_after_loss          metric 2, moved down to bets: over pairs of
                              consecutive bets in a session, the rank correlation
                              of a bet's return (net result / stake, -1 for a
                              loss) with the change to the next stake (log10 of
                              next stake / stake). Needs ``min_pairs`` pairs.
                              Negative = stakes go up after losses. Using return
                              and the change, not the net result and the next
                              stake's size, keeps a player's habit of similar
                              stakes from looking like chasing.
    *_undefined               1 where the metric could not be computed (set to 0)
Behaviour across and within days (Playtech's BetBuddy markers [#12]; none of
them is a quantity the labelling rules threshold):
    days_between_log10        log10 of the mean calendar days between the three
                              active days (frequency of play)
    frequency_increase        log10(first gap / second gap): above 0 when the
                              player comes back sooner the second time
                              (increase in play frequency)
    bets_trend                rank correlation of daily bets with active day 1-3:
                              +1 rising every day, -1 falling (trend consistency
                              of frequency); 0 when bets are the same each day
    n_games                   distinct games (provider x game type)
    stake_volatility          SD of log10 stake in ETH: spread of stakes, not size
                              (no exchange-rate movement)
    pace_log10                log10(1 + the median seconds between consecutive
                              bets in a session). A player whose sessions are all
                              single bets gets 3,600 s: their bets are at least
                              a session gap apart.
The first three need three active days and are missing for players with fewer.

Left out on purpose: the number of active days in the window. All positives
stayed, so they all have 3 observation days; a player with fewer days is known
to be negative, but only once the 21-day sample has passed. The SVM trains on
players who reached day 3 (``config/model_params.yaml``, ``svm.population``),
where the three-day features are defined and this leak does not arise.

Caveat: a bet may settle after the next bet is placed (on-chain), so a player
cannot always react to the last outcome; ``chase_after_loss`` is a noisy marker.

Writes:
    data/processed/observation_features.parquet   one row per player with
                                                  observation bets

Usage:
    python -m src.features.observation
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.evaluation import split
from src.features.common import PROCESSED_DIR, PROJECT_ROOT, load_config

OBSERVATION_FEATURES = PROCESSED_DIR / "observation_features.parquet"
BET_COLUMNS = ["player_id", "t_rel_minutes", "sample_day", "active_day", "window", "provider", "game_type",
               "bet_size", "payout_size", "bet_size_gbp", "net_loss_gbp", "success_probability"]
FEATURES = [
    "bets_log10",
    "bets_per_day_log10",
    "sessions_per_day",
    "session_median_min_log10",
    "stake_mean_log10",
    "stake_sd_log10",
    "stake_max_log10",
    "stake_change_log10",
    "bets_change_log10",
    "net_loss_slog10",
    "pwin_median",
    "chase_within",
    "chase_within_undefined",
    "chase_after_loss",
    "chase_after_loss_undefined",
    "days_between_log10",
    "frequency_increase",
    "bets_trend",
    "n_games",
    "stake_volatility",
    "pace_log10",
]


def observation_bets(aligned: pd.DataFrame, session_gap_minutes: float) -> pd.DataFrame:
    """The observation bets, in time order, with a session number per player."""
    obs = aligned[aligned["window"].eq("observation")].sort_values(["player_id", "t_rel_minutes"], kind="stable")
    gap = obs.groupby("player_id", sort=False)["t_rel_minutes"].diff()
    new = gap.isna() | (gap > session_gap_minutes)
    return obs.assign(session=new.astype("int64").groupby(obs["player_id"], sort=False).cumsum())


def group_spearman(df: pd.DataFrame, keys, x: str, y: str) -> pd.Series:
    """Spearman correlation of ``x`` and ``y`` within each group: Pearson on
    average ranks, so ties are handled. NaN where either is constant."""
    g = df.groupby(keys, sort=False)
    rx, ry = g[x].rank(method="average"), g[y].rank(method="average")
    dx = rx - rx.groupby([df[k] for k in keys], sort=False).transform("mean")
    dy = ry - ry.groupby([df[k] for k in keys], sort=False).transform("mean")
    parts = pd.DataFrame({"xy": dx * dy, "xx": dx * dx, "yy": dy * dy}).groupby([df[k] for k in keys], sort=False).sum()
    denom = np.sqrt(parts["xx"] * parts["yy"])
    return (parts["xy"] / denom).where(denom > 0)


def chase_within(obs: pd.DataFrame, min_session_bets: int) -> pd.Series:
    """Metric 1: mean over sessions of Spearman(stake, place in the session)."""
    size = obs.groupby(["player_id", "session"], sort=False)["bet_size"].transform("size")
    s = obs[size >= min_session_bets].assign(order=lambda d: d.groupby(["player_id", "session"], sort=False).cumcount())
    per_session = group_spearman(s, ["player_id", "session"], "order", "bet_size")
    return per_session.groupby(level="player_id", sort=False).mean()


def chase_after_loss(obs: pd.DataFrame, min_pairs: int) -> pd.Series:
    """Metric 2 at bet level: Spearman(return of a bet, log change to the next
    stake) over the player's consecutive pairs inside sessions."""
    nxt = obs.groupby(["player_id", "session"], sort=False)["bet_size"].shift(-1)
    pairs = obs.assign(ret=(obs["payout_size"] - obs["bet_size"]) / obs["bet_size"],
                       change=np.log10(nxt / obs["bet_size"]))[nxt.notna()]
    n = pairs.groupby("player_id", sort=False).size()
    rho = group_spearman(pairs, ["player_id"], "ret", "change")
    return rho.where(n.reindex(rho.index) >= min_pairs)


def three_day_trend(daily: pd.DataFrame) -> pd.Series:
    """Spearman correlation of each row's three values with 1, 2, 3; 0 for a
    constant row, missing for rows with fewer than three values."""
    ranks = daily.rank(axis=1)
    centred = ranks.sub(ranks.mean(axis=1), axis=0)
    num = centred.to_numpy() @ np.array([-1.0, 0.0, 1.0])
    denom = np.sqrt((centred**2).sum(axis=1) * 2.0)
    rho = pd.Series(np.where(denom > 0, num / denom.where(denom > 0, 1.0), 0.0), index=daily.index)
    return rho.where(daily.notna().all(axis=1))


def behaviour(obs: pd.DataFrame, session_gap_minutes: float) -> pd.DataFrame:
    """The #12 behaviour features (see the module docstring)."""
    day_of = obs.groupby(["player_id", "active_day"], sort=False)["sample_day"].first().unstack().reindex(columns=[1, 2, 3])
    gap1, gap2 = day_of[2] - day_of[1], day_of[3] - day_of[2]
    daily = obs.groupby(["player_id", "active_day"], sort=False).size().unstack().reindex(columns=[1, 2, 3])
    game = obs["provider"].astype("string") + ":" + obs["game_type"].astype("string").fillna("unknown")
    gap = obs.groupby(["player_id", "session"], sort=False)["t_rel_minutes"].diff() * 60
    pace = gap.groupby(obs["player_id"], sort=False).median().reindex(day_of.index).fillna(session_gap_minutes * 60)
    return pd.DataFrame(
        {
            "days_between_log10": np.log10((gap1 + gap2) / 2),
            "frequency_increase": np.log10(gap1 / gap2),
            "bets_trend": three_day_trend(daily),
            "n_games": game.groupby(obs["player_id"], sort=False).nunique(),
            "stake_volatility": np.log10(obs["bet_size"]).groupby(obs["player_id"], sort=False).std(ddof=0),
            "pace_log10": np.log10(1 + pace),
        }
    )


def features(aligned: pd.DataFrame, session_gap_minutes: float, cfg: dict) -> pd.DataFrame:
    """One row per player with observation bets: ``FEATURES``."""
    obs = observation_bets(aligned, session_gap_minutes)
    g = obs.groupby("player_id", sort=False)
    days = g["active_day"].nunique()
    sessions = obs.groupby(["player_id", "session"], sort=False)["t_rel_minutes"]
    session_min = (sessions.max() - sessions.min()).groupby(level="player_id", sort=False).median()
    stake = np.log10(obs["bet_size_gbp"])

    daily = obs.assign(stake=stake).groupby(["player_id", "active_day"], sort=False).agg(
        stake=("stake", "mean"), bets=("bet_size", "size"))
    first = daily.groupby(level="player_id", sort=False).first()
    last = daily.groupby(level="player_id", sort=False).last()
    net_loss = g["net_loss_gbp"].sum()

    out = pd.DataFrame(
        {
            "bets_log10": np.log10(g.size()),
            "bets_per_day_log10": np.log10(g.size() / days),
            "sessions_per_day": g["session"].nunique() / days,
            "session_median_min_log10": np.log10(1 + session_min),
            "stake_mean_log10": stake.groupby(obs["player_id"], sort=False).mean(),
            "stake_sd_log10": stake.groupby(obs["player_id"], sort=False).std(ddof=0),
            "stake_max_log10": stake.groupby(obs["player_id"], sort=False).max(),
            "stake_change_log10": last["stake"] - first["stake"],
            "bets_change_log10": np.log10(last["bets"]) - np.log10(first["bets"]),
            "net_loss_slog10": np.sign(net_loss) * np.log10(1 + net_loss.abs()),
            "pwin_median": g["success_probability"].median() * 100,
        }
    )
    for name, metric in (("chase_within", chase_within(obs, cfg["min_session_bets"])),
                         ("chase_after_loss", chase_after_loss(obs, cfg["min_pairs"]))):
        metric = metric.reindex(out.index)
        out[f"{name}_undefined"] = metric.isna().astype("int64")
        out[name] = metric.fillna(0.0)
    out = out.join(behaviour(obs, session_gap_minutes))
    return out[FEATURES].sort_index().rename_axis("player_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    cfg = load_config()
    aligned = pd.read_parquet(split.ALIGNED, columns=BET_COLUMNS)
    table = features(aligned, cfg["session_gap_minutes"], cfg["observation"])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_parquet(OBSERVATION_FEATURES, index=False)
    print(f"{len(table):,} players x {len(FEATURES)} features; "
          f"three-day features defined for {table['days_between_log10'].notna().sum():,}")
    for name in ("chase_within", "chase_after_loss"):
        print(f"  {name}: defined for {1 - table[f'{name}_undefined'].mean():.0%}")
    print(f"wrote {OBSERVATION_FEATURES.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
