"""Replication inputs for Sándor & Bakó (2024) [#14].

"Unmasking Risky Habits: Identifying and Predicting Problem Gamblers Through
Machine Learning Techniques", J Gambl Stud 40:1361-1382 (PMC11390795).
Code: github.com/sampaat/problem_gambler_prediction (R, 2022-04-23).
Data: Zenodo 10.5281/zenodo.5600259 (SatoshiDice, Bitcoin, 2012-13).

Where the paper's text and the authors' code disagree, this module follows the
code by default, because the code reproduces the published Tables 1 and 3
(checked with ``python -m src.features.validate_sandor_bako``). Each divergence
is a switch in ``config/features.yaml`` under ``sandor_bako_2024``:

=========================  =============================  ==========================
step                       code (default)                 paper text
=========================  =============================  ==========================
day index                  k-th distinct UTC date with    calendar days after the
                           a bet (``active_rank``)        first bet (``calendar``)
cohort entry               first bet date < last sample   "first 12 days of the
                           date - 10 days (days 1-10)     sample" (offset 8)
minimum bets in sample     > 2 (``min_bets: 3``)          not mentioned
last bet of each player    dropped (``drop_last_bet``)    not mentioned
session break              forward gap to next bet        "no more than 1 hour
                           > 3600 s; count = breaks + 1   ... inactive"
=========================  =============================  ==========================

Pipeline per 21-day sample (code order):
1. keep bets in [start, start + sample_days); keep players with >= min_bets;
2. compute each bet's forward gap to the player's next bet; drop the last bet;
3. index days; cohort = players whose first date passes the entry rule;
4. observation days 1-3 -> 25 prediction features (pivoted per day);
5. outcome days 4-10 -> 8 clustering features; ``label_stay`` = any bet there.

Mapping onto the Ethereum data: ``pwin`` = success_probability x 100 (the paper
uses each game's fixed win chance in percent); bets in ETH, not BTC; payout is
net (payout_size - bet_size). The log10-bet fill for days without bets is -5 in
the code (two orders of magnitude below SatoshiDice's 0.001 BTC minimum) and is
configurable (-4 for the 0.01 ETH minimum here). The authors chose their five
windows by eye from low BTC price volatility; that rule is not replicated, and
the default windows here are evenly spaced (or ``samples: all`` tiles the data).

Clustering itself (z-score, trimmed k-means k=2, 1% trim, Silhouette/Dunn) and
the intensive label are step 3; this module only builds their inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)

# Clustering inputs, in the order the code passes them to scale().
CLUSTER_FEATURES = [
    "ngames",
    "ndays",
    "session_per_day",
    "pwin_median",
    "pwin_width",
    "bet_max_log10",
    "bet_mean_log10",
    "payout_total",
]

DAILY_FEATURES = [
    "ngames",
    "session",
    "pwin_median",
    "pwin_width",
    "bet_max_log10",
    "bet_mean_log10",
    "payout_total",
]
DELTA_FEATURES = ["delta_ngames", "delta_bet_mean_log10"]


def sample_starts(bets: pd.DataFrame, cfg: dict) -> dict[str, pd.Timestamp]:
    """Named sample start dates from the config, or every consecutive window."""
    samples = cfg["samples"]
    if samples != "all":
        return {name: pd.Timestamp(start) for name, start in samples.items()}
    first = bets["bet_time"].min().normalize()
    last = bets["bet_time"].max().normalize()
    starts = pd.date_range(first, last - (cfg["sample_days"] - 1) * DAY, freq=f"{cfg['sample_days']}D")
    return {f"S{i:02d}": s for i, s in enumerate(starts, 1)}


def prepare_sample(bets: pd.DataFrame, start: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    """Steps 1-2: window, minimum bets, forward gaps, last-bet drop, derived columns."""
    end = start + cfg["sample_days"] * DAY
    w = bets.loc[(bets["bet_time"] >= start) & (bets["bet_time"] < end)]
    w = w.sort_values(["player_id", "bet_time"], kind="stable")
    n = w.groupby("player_id", sort=False)["bet_time"].transform("size")
    w = w.loc[n >= cfg["min_bets"]].copy()

    next_bet = w.groupby("player_id", sort=False)["bet_time"].shift(-1)
    w["gap_next_s"] = (next_bet - w["bet_time"]).dt.total_seconds()
    if cfg["drop_last_bet"]:
        w = w.loc[w["gap_next_s"].notna()].copy()

    w["date"] = w["bet_time"].dt.normalize()
    w["pwin"] = w["success_probability"] * 100
    w["log10_bet"] = np.log10(w["bet_size"])
    w["payout_value"] = w["payout_size"] - w["bet_size"]
    w["session_break"] = w["gap_next_s"] > cfg["session_gap_seconds"]
    return w


def day_map(w: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Step 3: one row per cohort player x betting date, with ``nthday``."""
    dm = w[["player_id", "date"]].drop_duplicates().sort_values(["player_id", "date"])
    dm["first_date"] = dm.groupby("player_id", sort=False)["date"].transform("min")
    if cfg["day_index"] == "active_rank":
        dm["nthday"] = dm.groupby("player_id", sort=False).cumcount() + 1
    elif cfg["day_index"] == "calendar":
        dm["nthday"] = (dm["date"] - dm["first_date"]) // DAY + 1
    else:
        raise ValueError("day_index must be 'active_rank' or 'calendar'")
    cutoff = dm["date"].max() - cfg["entry_cutoff_days_before_end"] * DAY
    return dm.loc[dm["first_date"] < cutoff]


def _summarise(g) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ngames": np.log10(g.size()),
            "session": g["session_break"].sum() + 1,
            "pwin_median": g["pwin"].median(),
            "pwin_width": g["pwin"].max() - g["pwin"].min(),
            "bet_max_log10": g["log10_bet"].max(),
            "bet_mean_log10": g["log10_bet"].mean(),
            "payout_total": g["payout_value"].sum(),
        }
    )


def cluster_features(outcome_bets: pd.DataFrame) -> pd.DataFrame:
    """Step 5: the 8 clustering inputs over outcome days (plus one unused extra)."""
    g = outcome_bets.groupby("player_id", sort=False)
    f = _summarise(g)
    f["ndays"] = g["date"].nunique()
    f["session_per_day"] = f.pop("session") / f["ndays"]
    f["payout_total_to_median_bet"] = f["payout_total"] / g["bet_size"].median()
    return f[CLUSTER_FEATURES + ["payout_total_to_median_bet"]]


def prediction_features(observe_bets: pd.DataFrame, obs_days: int, fill: dict) -> pd.DataFrame:
    """Step 4: daily aggregates over observation days, pivoted to ``<feature>_<day>``.

    Deltas are taken between consecutive *observed* days, as in the code
    (``lag()`` over the player's daily rows).
    """
    daily = _summarise(observe_bets.groupby(["player_id", "nthday"], sort=True)).reset_index()
    by_player = daily.groupby("player_id", sort=False)
    daily["delta_ngames"] = daily["ngames"] - by_player["ngames"].shift(1)
    daily["delta_bet_mean_log10"] = daily["bet_mean_log10"] - by_player["bet_mean_log10"].shift(1)

    wide = daily.pivot(index="player_id", columns="nthday")
    wide = wide.reindex(
        columns=pd.MultiIndex.from_product([DAILY_FEATURES + DELTA_FEATURES, range(1, obs_days + 1)])
    )
    wide.columns = [f"{feat}_{day}" for feat, day in wide.columns]
    for feat in DAILY_FEATURES:
        cols = [f"{feat}_{d}" for d in range(1, obs_days + 1)]
        wide[cols] = wide[cols].fillna(fill[feat])
    return wide.drop(columns=[f"{d}_1" for d in DELTA_FEATURES])


def build_sample(bets: pd.DataFrame, start: pd.Timestamp, cfg: dict) -> tuple[pd.DataFrame, dict]:
    w = prepare_sample(bets, start, cfg)
    dm = day_map(w, cfg)
    obs_days, last_day = cfg["observation_days"], cfg["outcome_last_day"]

    # Table 1 of the paper counts the prepared sample, before the cohort rule.
    report = {
        "start": str(start.date()),
        "end": str((start + (cfg["sample_days"] - 1) * DAY).date()),
        "bets": int(len(w)),
        "users": int(w["player_id"].nunique()),
        "volume": float(w["bet_size"].sum()),
        "median_bet": float(w["bet_size"].median()),
    }

    w = w.merge(dm[["player_id", "date", "nthday", "first_date"]], on=["player_id", "date"])
    observe = w.loc[w["nthday"] <= obs_days]
    outcome = w.loc[w["nthday"].between(obs_days + 1, last_day)]

    fill = cfg["prediction_fill"]
    table = prediction_features(observe, obs_days, fill).join(cluster_features(outcome))
    table["label_stay"] = table.index.isin(outcome["player_id"].unique())
    table["first_date"] = dm.groupby("player_id", sort=False)["first_date"].first()

    report |= {
        "cohort_n": int(len(table)),
        "retained_n": int(table["label_stay"].sum()),
        "retention_rate": float(table["label_stay"].mean()) if len(table) else None,
    }
    return table.rename_axis("player_id").reset_index(), report


def build(bets: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """All samples stacked: one row per sample x cohort player."""
    tables, reports = [], {}
    for name, start in sample_starts(bets, cfg).items():
        table, report = build_sample(bets, start, cfg)
        tables.append(table.assign(sample=name))
        reports[name] = report
    out = pd.concat(tables, ignore_index=True)
    lead = ["sample", "player_id", "first_date", "label_stay"]
    return out[lead + [c for c in out.columns if c not in lead]], {"samples": reports}
