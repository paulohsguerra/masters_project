"""Per-player threshold markers for rule-based labelling (Objective 2).

For every player, computes the quantities behind the thresholds in
``config/regulatory_thresholds.yaml`` and the five boolean triggers of the
"Rule-based labelling" cell in ``notebooks/00_project_diary.ipynb``. Why each
threshold and its source: ``references/thresholds.md``.

    t1  long session         any session longer than ``long_session_minutes``
    t2  long time gambling   more than ``daily_active_hours`` of active time in
                             one player-relative day
    t3  extremely heavy loss net loss of ``extreme_loss_gbp_30d`` (GBP) or more
                             in any rolling 30 days
    t4  heavy loss           net loss of ``heavy_loss_gbp_30d`` (GBP) or more in
                             any rolling 30 days
    t5  top 5% gamblers      total ETH wagered strictly above the
                             ``top_wagered_percentile``-th percentile (#16's
                             ``np.percentile`` with ``>``)

t3 and t4 are the same measure at two levels, so every t3 player is also a t4
player. ``n_markers`` counts all five triggers, so a loss of £500 or more counts
twice.

Sessions and days come from ``features.common.index_bets`` with the settings in
``config/features.yaml``, so they match the features:

* A session runs from its first bet to its last, so a one-bet session lasts 0.
* Active time in a day sums the gaps between consecutive bets of one session.
  Each gap counts toward the day of the earlier bet.
* Money is converted at each bet's daily ETH/GBP rate (``src/data/eth_gbp.py``).

Markers use every bet they are given. To label on a window alone (e.g. the
outcome days), pass only that window's bets.

Writes ``data/processed/markers.parquet`` (one row per player) and
``reports/03_markers_summary.json``: flag counts, candidate combination rules
and sensitivity checks.

Usage:
    python -m src.labelling.markers
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.features.common import (
    PROCESSED_DIR,
    PROJECT_ROOT,
    index_bets,
    load_bets,
    load_config,
)

THRESHOLDS_PATH = PROJECT_ROOT / "config" / "regulatory_thresholds.yaml"
SUMMARY = PROJECT_ROOT / "reports" / "03_markers_summary.json"
MARKERS = ["t1", "t2", "t3", "t4", "t5"]
# One trigger per dimension (session, day, money, involvement). t4 is left out
# of the counting rules: it contains t3, so counting both counts money twice.
DISTINCT = ["t1", "t2", "t3", "t5"]

# Candidate confident-positive rules, compared in references/thresholds.md §4.
# Choosing one is a step 3 decision.
RULES = {
    "t3 or t2 or (t5 and t1)": lambda f: f.t3 | f.t2 | (f.t5 & f.t1),
    "t3 and t1": lambda f: f.t3 & f.t1,
    ">= 3 of t1, t2, t3, t5": lambda f: f[DISTINCT].sum(axis=1) >= 3,
    "t3 and (t2 or t5)": lambda f: f.t3 & (f.t2 | f.t5),
    "t3 and t2": lambda f: f.t3 & f.t2,
    "t4 and t2": lambda f: f.t4 & f.t2,
    "all of t1, t2, t3, t5": lambda f: f[DISTINCT].all(axis=1),
    # Added 2026-10-19 and chosen for the SVM (config/model_params.yaml,
    # labelling.rule): each half pairs a strong marker with a weaker one from the
    # other dimension (references/thresholds.md §4.1).
    "(t4 and t2) or (t3 and t1)": lambda f: (f.t4 & f.t2) | (f.t3 & f.t1),
}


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
    """One row per player: the measured values the markers threshold."""
    players = pd.Index(indexed["player_id"].unique(), name="player_id")
    g = indexed.groupby("player_id", sort=False)
    minutes = session_minutes(indexed)
    s = minutes.groupby(level="player_id", sort=False)
    month = indexed["bet_time"].dt.to_period("M")

    q = pd.DataFrame(
        {
            "n_bets": g.size(),
            "n_sessions": s.size(),
            "n_long_sessions": (minutes > long_session_minutes).groupby(level="player_id", sort=False).sum(),
            "max_session_hours": s.max() / 60,
            "max_daily_active_hours": daily_active_hours(indexed).groupby(level=0, sort=False).max(),
            "max_net_loss_gbp_30d": max_rolling_sum(indexed, "net_loss_gbp"),
            "max_net_loss_gbp_month": indexed.groupby(["player_id", month], sort=False)["net_loss_gbp"]
            .sum()
            .groupby(level=0, sort=False)
            .max(),
            "total_wagered": g["bet_size"].sum(),
            "total_wagered_gbp": g["bet_size_gbp"].sum(),
            "net_loss_gbp": g["net_loss_gbp"].sum(),
            "n_games": g["game"].nunique(),
        }
    ).reindex(players)
    q["prop_long_sessions"] = q["n_long_sessions"] / q["n_sessions"]
    return q


def top_wagered_cutoff(total_wagered: pd.Series, t: dict) -> float:
    """The t5 cutoff: the ``top_wagered_percentile``-th percentile of ``total_wagered``."""
    return float(np.percentile(total_wagered, t["top_wagered_percentile"]))


def flags(q: pd.DataFrame, t: dict, t5_cutoff: float | None = None) -> pd.DataFrame:
    """Triggers t1-t5 from ``quantities`` and the ``thresholds`` config block.

    t1-t4 are fixed thresholds. t5 is relative: by default its cutoff is taken
    from the players in ``q``. Pass ``t5_cutoff`` to apply a cutoff fitted
    elsewhere (e.g. on training players only, ``src/evaluation/split.py``).
    """
    cutoff = top_wagered_cutoff(q["total_wagered"], t) if t5_cutoff is None else t5_cutoff
    loss = q["max_net_loss_gbp_30d"]
    return pd.DataFrame(
        {
            "t1": q["n_long_sessions"] > 0,
            "t2": q["max_daily_active_hours"] > t["daily_active_hours"],
            "t3": loss >= t["extreme_loss_gbp_30d"],
            "t4": loss >= t["heavy_loss_gbp_30d"],
            "t5": q["total_wagered"] > cutoff,
        }
    )


def rule_labels(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Every label built from a t1..t5 block (columns ``<prefix>t1``..``<prefix>t5``).

    Returns the five triggers, every ``RULES`` rule, ``any rule`` (their union)
    and ``any trigger``. A row with any NA trigger gets NA throughout.
    """
    t = df[[f"{prefix}{m}" for m in MARKERS]].copy()
    t.columns = MARKERS
    na = t.isna().any(axis=1)
    t = t.fillna(False).astype(bool)
    out = t.copy()
    for name, rule in RULES.items():
        out[name] = rule(t)
    out["any rule"] = out[list(RULES)].any(axis=1)
    out["any trigger"] = t.any(axis=1)
    out = out.astype("boolean")
    out[na.to_numpy()] = pd.NA
    return out


def _count(mask: pd.Series) -> dict:
    n = int(mask.sum())
    return {"players": n, "share": round(n / len(mask), 4) if len(mask) else None}


def summarise(indexed: pd.DataFrame, q: pd.DataFrame, f: pd.DataFrame, cfg: dict) -> dict:
    """Flag counts, rules and checks, for all players and for the
    minimum-activity cohort."""
    t = cfg["thresholds"]
    cohort = q["n_bets"] >= cfg["cohort_min_bets"]

    def both(mask: pd.Series) -> dict:
        return {"all": _count(mask), "cohort": _count(mask[cohort])}

    minutes = session_minutes(indexed)
    long = minutes > t["long_session_minutes"]

    # Every money threshold, alone and with t2 (the time trigger).
    loss = q["max_net_loss_gbp_30d"]
    levels = sorted(
        {t["heavy_loss_gbp_30d"], t["extreme_loss_gbp_30d"], *t["net_loss_gbp_30d_sensitivity"]}
    )
    money = {
        f"gbp_{gbp}": {
            "rolling_30d": both(loss >= gbp),
            "rolling_30d and t2": both((loss >= gbp) & f["t2"]),
            "calendar_month_players": int((q["max_net_loss_gbp_month"] >= gbp).sum()),
        }
        for gbp in levels
    }

    # t3 and t4 against a single ETH/GBP rate instead of the daily one. Every
    # day in the data period has bets, so these are the period's daily rates.
    rates = indexed.groupby(indexed["bet_time"].dt.normalize())["eth_gbp"].first()
    max_loss_eth = max_rolling_sum(indexed, "net_loss").reindex(q.index)
    fixed_rate = {}
    for marker, gbp in [("t3", t["extreme_loss_gbp_30d"]), ("t4", t["heavy_loss_gbp_30d"])]:
        fixed_rate[marker] = {}
        for name, rate in {"mean": rates.mean(), "min": rates.min(), "max": rates.max()}.items():
            fixed = max_loss_eth * rate >= gbp
            fixed_rate[marker][name] = {
                "eth_gbp": round(float(rate), 2),
                "players": int(fixed.sum()),
                "differ_from_daily": int((fixed != f[marker]).sum()),
            }

    return {
        "players": int(len(q)),
        "cohort_min_bets": cfg["cohort_min_bets"],
        "cohort_players": int(cohort.sum()),
        "markers": {m: both(f[m]) for m in MARKERS},
        "no_marker": both(~f[MARKERS].any(axis=1)),
        "rules": {name: both(rule(f)) for name, rule in RULES.items()},
        "overlaps": {
            f"{a} and {b}": int((f[a] & f[b]).sum())
            for i, a in enumerate(MARKERS)
            for b in MARKERS[i + 1 :]
        },
        "t1_long_session": {
            "sessions": int(len(minutes)),
            "share_sessions_long": round(float(long.mean()), 4),
            "median_session_minutes": round(float(minutes.median()), 1),
            "median_session_minutes_multi_bet": round(float(minutes[minutes > 0].median()), 1),
            "players_ge2_long_sessions": int((q["n_long_sessions"] >= 2).sum()),
            "players_half_sessions_long": int((q["prop_long_sessions"] >= 0.5).sum()),
        },
        "t2_long_time_gambling": {
            "players_single_session_over_limit": int(
                (q["max_session_hours"] > t["daily_active_hours"]).sum()
            ),
        },
        "t3_t4_net_loss": {
            "total_net_loss_gbp": round(float(q["net_loss_gbp"].sum()), 0),
            "levels": money,
            "fixed_rate": fixed_rate,
        },
        "t5_top_wagered": {
            "cutoff_eth": round(float(np.percentile(q["total_wagered"], t["top_wagered_percentile"])), 2),
            "cutoff_gbp": round(float(np.percentile(q["total_wagered_gbp"], t["top_wagered_percentile"])), 0),
        },
        "many_activities": {
            "distinct_games": int(indexed["game"].nunique()),
            "players_at_or_above": int((q["n_games"] >= t["many_activities"]).sum()),
        },
    }


def build(indexed: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """One row per player (quantities, triggers, trigger count) and the summary.
    ``indexed`` needs the ``*_gbp`` columns (``load_bets(gbp=True)``)."""
    t = cfg["thresholds"]
    q = quantities(indexed, t["long_session_minutes"])
    f = flags(q, t)
    table = q.join(f)
    table["n_markers"] = f[MARKERS].sum(axis=1)
    return table.reset_index(), summarise(indexed, q, f, cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    fcfg = load_config()
    cfg = load_config(THRESHOLDS_PATH)
    bets = load_bets(gbp=True)
    print(f"bets: {len(bets):,} | players: {bets['player_id'].nunique():,}")
    indexed = index_bets(bets, fcfg["session_gap_minutes"], fcfg["project"]["day_definition"])

    table, report = build(indexed, cfg)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "markers.parquet"
    table.to_parquet(out, index=False)
    SUMMARY.write_text(json.dumps(report, indent=2))

    for m, c in report["markers"].items():
        print(f"  {m}: {c['all']['players']:,} ({c['all']['share']:.1%})")
    for name, c in report["rules"].items():
        print(f"  rule {name}: {c['all']['players']:,} ({c['all']['share']:.1%})")
    print(f"{len(table):,} rows -> {out.relative_to(PROJECT_ROOT)}")
    print(f"summary -> {SUMMARY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
