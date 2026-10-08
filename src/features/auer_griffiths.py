"""Replication inputs for Auer & Griffiths (2024) [#3].

"An empirical attempt to identify binge gambling utilizing account-based player
tracking data", Addiction Research & Theory 32(4):264-273. Code: osf.io/4ub25.

Their design, and how it maps onto the Scholten et al. (2020) Ethereum data:

Cohort
    Paper: "registered before January 2023 and placed at least one bet between
    January and March 2023" (N=150,895). No minimum activity beyond one bet.
    Here: >= 1 bet in ``cluster_window``. On-chain there is no registration, so
    "registered before" is approximated by "first bet in the cleaned data before
    the window starts" (``require_first_bet_before_window``).

Windows
    Paper: cluster on Jan-Mar 2023, then apply the fitted model to Apr-Jun 2023
    to test stability; players with no bets in Apr-Jun are "inactive".
    Here: the same calendar quarters, by default in 2019 (all three casinos are
    live; FCK closes 2019-07-02).

Features (14 in the paper; 8 observable here, money in ETH not GBP)
    paper variable (OSF notebook name)            -> column here
    Number of gambling days (num_activeDays)      -> active_days
    Mean days between gambling days (day_diff)    -> day_gap_mean
    SD days between gambling days (std_day_diff)  -> day_gap_sd
    Total gambling sessions (num_sessions)        -> n_sessions
    Mean bet per game (avg_bet_eur)               -> mean_bet
    SD bet per game (stddev_bet_eur)              -> sd_bet
    Mean bet per day (avg_amt_betPerActiveDay)    -> wagered_per_active_day
    Sessions per day (avg_num_sessionsPerActiveDay) -> sessions_per_active_day
    Not observable (no deposit or balance data): mean and SD deposit, amount
    deposited per day, deposits per day, deposits per session, % of sessions
    ending with balance < GBP 5.

Gambling days are UTC calendar days. Day-gap mean/SD are NaN for players with
one gambling day, as in the paper ("the standard deviation was not defined").
The paper does not say how those NaNs entered k-means, nor how a session is
defined; both are left to the clustering step and to ``config/features.yaml``.
"""
from __future__ import annotations

import pandas as pd

from src.features.common import aggregate, calendar_day_gaps, index_bets, select_dates

# Order follows the paper's Appendix 1, restricted to observable variables.
CLUSTER_FEATURES = [
    "active_days",
    "day_gap_mean",
    "day_gap_sd",
    "n_sessions",
    "mean_bet",
    "sd_bet",
    "wagered_per_active_day",
    "sessions_per_active_day",
]

UNAVAILABLE_FEATURES = [
    "avg_deposit",
    "sd_deposit",
    "deposited_per_active_day",
    "deposits_per_active_day",
    "deposits_per_session",
    "pct_sessions_low_balance",
]


def window_features(indexed: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    window = select_dates(indexed, start, end)
    feats = aggregate(window).join(calendar_day_gaps(window))
    return feats[CLUSTER_FEATURES + ["n_bets", "total_wagered"]]


def build(bets: pd.DataFrame, cfg: dict, session_gap_minutes: float) -> tuple[pd.DataFrame, dict]:
    """Return the long feature table (one row per player x period) and a report.

    ``period`` is ``'cluster'`` (fit window) or ``'stability'`` (apply window).
    Cohort players with no bets in the stability window get a row with
    ``inactive=True`` and NaN features, matching the paper's "inactivity" group.
    """
    indexed = index_bets(bets, session_gap_minutes, day_definition="calendar")
    c_start, c_end = cfg["cluster_window"]
    s_start, s_end = cfg["stability_window"]

    cluster = window_features(indexed, c_start, c_end)
    n_any_bet = len(cluster)
    if cfg["require_first_bet_before_window"]:
        first = indexed.groupby("player_id", sort=False)["first_bet_time"].first()
        prior = first.index[first < pd.Timestamp(c_start)]
        cluster = cluster.loc[cluster.index.isin(prior)]

    stability = window_features(indexed, s_start, s_end).reindex(cluster.index)
    stability["inactive"] = stability["n_bets"].isna()
    cluster["inactive"] = False

    table = pd.concat(
        [cluster.assign(period="cluster"), stability.assign(period="stability")]
    ).rename_axis("player_id").reset_index()

    report = {
        "cluster_window": [c_start, c_end],
        "stability_window": [s_start, s_end],
        "require_first_bet_before_window": cfg["require_first_bet_before_window"],
        "players_with_bet_in_cluster_window": int(n_any_bet),
        "cohort_players": int(len(cluster)),
        "single_gambling_day_players": int((cluster["active_days"] == 1).sum()),
        "inactive_in_stability_window": int(stability["inactive"].sum()),
        "features_replicated": CLUSTER_FEATURES,
        "features_unavailable": UNAVAILABLE_FEATURES,
    }
    return table, report
