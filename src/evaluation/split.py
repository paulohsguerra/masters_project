"""Sándor & Bakó's design on each player's own clock, and a stratified,
player-level train/test split (Objective 4).

Where the split sits in the pipeline:

0. Rule triggers T1-T4 on each player's outcome window. They are fixed
   thresholds on one player's own bets, so computing them for every player
   shares nothing between players.
1. **The split**, stratified on step 0.
2. Everything fitted to data uses training players only: the T5 cutoff, the
   choice of labelling rule, the scaler, DBSCAN and the SVM.
3. One final evaluation on the test players.

The split therefore comes after the rule triggers and before anything is fitted.

The design follows Sándor & Bakó (2024) [#14], whose code counts a day as a
UTC date with a bet:

- ``sample_day`` d is the d-th UTC date from the date of the player's first
  observed bet (d = 1 is that date). The **sample** is days 1-21.
- ``active_day`` k counts the dates with a bet.
- **Observation window**: active days 1-3 inside the sample (features).
- **Outcome window**: active days 4-10 inside the sample (labels).
- ``stayed``: the player has an outcome window (#14's ``label_stay``). A
  player who did not stay has no outcome bets, so every trigger is False, as
  #14 gives non-stayers ``label_addict = FALSE``.
- Cohort: players whose sample is fully inside the data, with at least
  ``min_bets`` bets in it (#14's code: more than 2).

#14 draws 21-day *calendar* samples, and a player's day 1 is their first date
in the sample, which may not be their first bet. Here each sample starts at
the player's own first observed bet. Every player gets the full 21 days (#14:
11 to 21), and a returning player is never taken for a new one. The calendar
replication is ``src/features/sandor_bako.py``.

Left-censoring: a player whose first bet falls within ``left_censor_days`` of
the data start may have gambled before it (Etheroll was already live), so
their day 1 may not be their first. They get a set and fold like everyone
else, so the margin can be varied without moving anyone. The headline cohort
leaves them out.

Writes:
    data/interim/bets_aligned.parquet   bets on each player's clock, with ``window``;
                                        no calendar times
    data/processed/splits.parquet       one row per player: cohort flags, ``stayed``,
                                        outcome triggers t1..t5, strat_key, set, fold
    reports/04_splits_summary.json      sizes, positives and balance

Usage:
    python -m src.evaluation.split
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.features.common import DAY, PROCESSED_DIR, PROJECT_ROOT, index_bets, load_config
from src.labelling import markers

MODEL_PARAMS = PROJECT_ROOT / "config" / "model_params.yaml"
BETS_GBP = PROJECT_ROOT / "data" / "interim" / "clean_bets_gbp.parquet"
ALIGNED = PROJECT_ROOT / "data" / "interim" / "bets_aligned.parquet"
SPLITS = PROCESSED_DIR / "splits.parquet"
SUMMARY = PROJECT_ROOT / "reports" / "04_splits_summary.json"

FIXED = ["t1", "t2", "t3", "t4"]  # fixed thresholds: safe to compute before the split
CALENDAR = ["bet_time", "payout_time", "first_bet_time"]

# An artificial start for the aligned clock, not a real date. to_clock() puts
# every player's first bet here so that index_bets() and markers.py, which only
# use time differences, run on aligned bets unchanged.
EPOCH = pd.Timestamp("2000-01-01")


def player_clock(bets: pd.DataFrame, session_gap_minutes: float) -> pd.DataFrame:
    """``index_bets`` plus each bet's place on the player's own clock.

    Adds ``t_rel`` (time since the player's first bet), ``sample_day`` (the d-th
    UTC date from the first bet's date) and ``active_day`` (k: the k-th date
    with a bet). ``day`` from ``index_bets`` is kept for T2, which counts hours
    per 24 h from the first bet (``config/regulatory_thresholds.yaml``).
    """
    df = index_bets(bets, session_gap_minutes)
    df["t_rel"] = df["bet_time"] - df["first_bet_time"]
    first_date = df["first_bet_time"].dt.normalize()
    df["sample_day"] = ((df["bet_time"].dt.normalize() - first_date) // DAY).astype("int64") + 1
    new_date = df.groupby("player_id", sort=False)["sample_day"].diff().ne(0)
    df["active_day"] = new_date.astype("int64").groupby(df["player_id"], sort=False).cumsum()
    return df


def windows(clock: pd.DataFrame, s: dict) -> pd.Series:
    """Each bet's window: ``observation``, ``outcome`` or ``outside``."""
    in_sample = clock["sample_day"] <= s["sample_days"]
    k = clock["active_day"]
    return pd.Series(
        np.select(
            [in_sample & k.between(*s["observation_active_days"]), in_sample & k.between(*s["outcome_active_days"])],
            ["observation", "outcome"],
            default="outside",
        ),
        index=clock.index,
        name="window",
    )


def aligned(clock: pd.DataFrame) -> pd.DataFrame:
    """The bets for modelling: the clock without calendar times or index columns.

    ``payout_time`` is unreliable (notebooks/00_preprocessing.ipynb, section 3.3).
    """
    out = clock.drop(columns=CALENDAR + ["day", "session", "net_loss", "game"], errors="ignore")
    out.insert(1, "t_rel", out.pop("t_rel"))
    out.insert(2, "t_rel_minutes", out["t_rel"].dt.total_seconds() / 60)
    return out


def to_clock(aligned_bets: pd.DataFrame) -> pd.DataFrame:
    """Aligned bets with an artificial ``bet_time = EPOCH + t_rel`` (not a date),
    so ``index_bets`` can rebuild sessions from them."""
    return aligned_bets.assign(bet_time=EPOCH + aligned_bets["t_rel"])


def player_table(clock: pd.DataFrame, s: dict) -> pd.DataFrame:
    """One row per player: who has a complete sample, who stayed, who is in the cohort.

    ``first_bet_time`` is for censoring and audit only, never a feature.
    """
    g = clock.groupby("player_id", sort=False)
    first = g["first_bet_time"].first()
    data_start = clock["bet_time"].min()
    last_date = clock["bet_time"].max().normalize()
    sample = clock[clock["sample_day"] <= s["sample_days"]].groupby("player_id", sort=False)

    t = pd.DataFrame({"first_bet_time": first})
    t["left_censored"] = first < data_start + pd.Timedelta(days=s["left_censor_days"])
    t["sample_complete"] = first.dt.normalize() + (s["sample_days"] - 1) * DAY <= last_date
    t["bets_in_sample"] = sample.size().reindex(t.index, fill_value=0)
    t["active_days_in_sample"] = sample["active_day"].max().reindex(t.index, fill_value=0)
    t["stayed"] = t["active_days_in_sample"] >= s["outcome_active_days"][0]
    t["eligible"] = t["sample_complete"] & (t["bets_in_sample"] >= s["min_bets"])
    t["cohort"] = t["eligible"] & ~t["left_censored"]
    return t.sort_index()


def outcome_quantities(clock: pd.DataFrame, players: pd.Index, thresholds: dict) -> pd.DataFrame:
    """``markers.quantities`` on each player's outcome bets, for ``players``.

    Sessions and 30-day sums come from the full-history index, so they do not
    restart at the window. Players with no outcome bets get zeros.
    """
    out = clock[(clock["window"] == "outcome") & clock["player_id"].isin(players)]
    if out.empty:
        q = markers.quantities(clock.iloc[:1], thresholds["long_session_minutes"]).iloc[:0]
    else:
        q = markers.quantities(out, thresholds["long_session_minutes"])
    return q.reindex(players).fillna(0)


def activity_tier(active_days: pd.Series, edges: list[int]) -> pd.Series:
    """Active days in the sample, binned at ``edges``: e.g. [3, 6, 9] gives
    ``1-3`` (did not stay), ``4-6``, ``7-9`` and ``10+``."""
    bins = [0, *edges, np.inf]
    labels = [f"{lo + 1}-{hi}" for lo, hi in zip(bins[:-2], bins[1:-1])] + [f"{edges[-1] + 1}+"]
    return pd.cut(active_days, bins, labels=labels).astype(str).rename("tier")


def stratify_key(triggers: pd.DataFrame, tier: pd.Series, min_group: int) -> pd.Series:
    """Stratification key: the t1..t4 pattern and the activity tier, e.g. ``"1011|4-6"``.

    Combinations with fewer than ``min_group`` players are pooled into ``"rare"``.
    """
    pattern = triggers[FIXED].astype(bool).astype(int).astype(str).agg("".join, axis=1)
    key = pattern + "|" + tier.reindex(pattern.index)
    key = key.where(key.map(key.value_counts()) >= min_group, "rare")
    if (key == "rare").sum() and (key == "rare").sum() < min_group:
        raise ValueError(f"the pooled 'rare' stratum has {(key == 'rare').sum()} players, fewer than {min_group}")
    return key.rename("strat_key")


def assign_splits(key: pd.Series, test_size: float, n_splits: int, seed: int) -> pd.DataFrame:
    """``set`` (train/test) and ``fold`` (0..n_splits-1; -1 for test) per player,
    both stratified on ``key``. Deterministic for a given key order and seed."""
    ids = key.index.to_numpy()
    train_ids, _ = train_test_split(ids, test_size=test_size, stratify=key.to_numpy(), random_state=seed)
    out = pd.DataFrame({"set": "test", "fold": -1}, index=key.index)
    out.loc[train_ids, "set"] = "train"
    train = key.loc[train_ids]
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, idx) in enumerate(folds.split(np.zeros(len(train)), train.to_numpy())):
        out.loc[train.index[idx], "fold"] = fold
    return out


def labels(players: pd.DataFrame) -> pd.DataFrame:
    """``stayed`` and every rule-based label on the outcome window (``outcome_t1``..``t5``)."""
    out = markers.rule_labels(players, "outcome_")
    out.insert(0, "stayed", players["stayed"].astype("boolean"))
    return out


def positive_rates(lab: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """Share of positives per label (rows) in each part (columns): all, train,
    test and every training fold."""
    lab = lab.astype("Float64")
    cols = {"all": lab.mean()}
    for name, g in lab.groupby(parts["set"].to_numpy()):
        cols[name] = g.mean()
    train = parts["set"].eq("train").to_numpy()
    for fold, g in lab[train].groupby(parts.loc[train, "fold"].to_numpy()):
        cols[f"fold {fold}"] = g.mean()
    return pd.DataFrame(cols).astype(float).reindex(lab.columns)


def balance(lab: pd.DataFrame, parts: pd.DataFrame) -> dict:
    """Counts and rates per label, with the train-test gap and the fold-to-fold spread."""
    rates = positive_rates(lab, parts)
    folds = [c for c in rates.columns if c.startswith("fold")]
    train = parts["set"].eq("train").to_numpy()
    return {
        name: {
            "positives": int(lab[name].sum()),
            "positives_train": int(lab[name][train].sum()),
            "positives_test": int(lab[name][~train].sum()),
            "rate_train": round(float(rates.loc[name, "train"]), 4),
            "rate_test": round(float(rates.loc[name, "test"]), 4),
            "gap_train_test_pp": round(float(abs(rates.loc[name, "train"] - rates.loc[name, "test"]) * 100), 2),
            "fold_spread_pp": round(float((rates.loc[name, folds].max() - rates.loc[name, folds].min()) * 100), 2),
        }
        for name in lab.columns
    }


def left_censor_sensitivity(players: pd.DataFrame, margins: list[int]) -> dict:
    """Cohort size and labels when the left-censoring margin is ``margins`` days."""
    start = players["first_bet_time"].min()
    out = {}
    for m in margins:
        c = players[players["eligible"] & (players["first_bet_time"] >= start + pd.Timedelta(days=m))]
        lab = labels(c)
        out[str(m)] = {
            "cohort": int(len(c)),
            "test": int(c["set"].eq("test").sum()),
            "stayed": int(lab["stayed"].sum()),
            "any_rule": int(lab["any rule"].sum()),
            "any_rule_rate": round(float(lab["any rule"].astype(float).mean()), 4),
        }
    return out


def summarise(players: pd.DataFrame, s: dict, n_splits: int, t5: dict) -> dict:
    c = players[players["cohort"]]
    stayers = c[c["stayed"]]
    train = c[c["set"].eq("train")]
    lab_train = labels(train)
    return {
        "seed": s["seed"],
        "test_size": s["test_size"],
        "n_splits": n_splits,
        "design": {k: s[k] for k in ("sample_days", "observation_active_days", "outcome_active_days", "min_bets")},
        "players": {
            "all": int(len(players)),
            "sample_incomplete": int((~players["sample_complete"]).sum()),
            "too_few_bets": int((players["sample_complete"] & (players["bets_in_sample"] < s["min_bets"])).sum()),
            "eligible": int(players["eligible"].sum()),
            "left_censored": int((players["eligible"] & players["left_censored"]).sum()),
            "cohort": int(len(c)),
            "cohort_stayed": int(len(stayers)),
            "train": int(len(train)),
            "test": int(c["set"].eq("test").sum()),
            "per_fold": {int(k): int(v) for k, v in train["fold"].value_counts().sort_index().items()},
        },
        "strata": {str(k): int(v) for k, v in players.loc[players["eligible"], "strat_key"].value_counts().items()},
        "t5_cutoff_eth": t5,
        "balance_cohort": balance(labels(c), c),
        "balance_stayers": balance(labels(stayers).drop(columns="stayed"), stayers),
        # Step 3 chooses the labelling rule from these training-player rates only.
        "rule_rates_train": {
            name: {
                "cohort": round(float(lab_train[name].astype(float).mean()), 4),
                "stayers": round(float(lab_train.loc[train["stayed"].to_numpy(), name].astype(float).mean()), 4),
            }
            for name in lab_train.columns
            if name != "stayed"
        },
        "left_censor_sensitivity": left_censor_sensitivity(players, s["left_censor_sensitivity_days"]),
    }


def build(bets: pd.DataFrame, eval_cfg: dict, thresholds: dict, session_gap_minutes: float):
    """The clock (with calendar times; ``aligned`` strips them), the player
    table (with set, fold and outcome triggers) and the summary.

    The order below is the pipeline order: fixed triggers, split, then the T5
    cutoff from training players.
    """
    s = eval_cfg["split"]
    clock = player_clock(bets, session_gap_minutes)
    clock["window"] = windows(clock, s)
    players = player_table(clock, s)
    eligible = players.index[players["eligible"]]

    # Step 0: fixed-threshold triggers on the outcome window.
    q = outcome_quantities(clock, eligible, thresholds)
    fixed = markers.flags(q, thresholds)[FIXED]

    # Step 1: the split, stratified on the triggers and the activity tier.
    tier = activity_tier(players.loc[eligible, "active_days_in_sample"], s["activity_tier_edges"])
    players["strat_key"] = stratify_key(fixed, tier, s["min_group"])
    players = players.join(assign_splits(players.loc[eligible, "strat_key"], s["test_size"], eval_cfg["n_splits"], s["seed"]))
    players["set"] = players["set"].fillna("excluded")
    players["fold"] = players["fold"].fillna(-1).astype("int64")

    # Step 2: T5's cutoff from training players who stayed (non-stayers wager 0).
    fit = players.index[players["set"].eq("train") & players["stayed"]]
    cutoff = markers.top_wagered_cutoff(q.loc[fit, "total_wagered"], thresholds)
    pooled = markers.top_wagered_cutoff(q.loc[players.loc[eligible, "stayed"], "total_wagered"], thresholds)
    triggers = markers.flags(q, thresholds, t5_cutoff=cutoff).astype("boolean")
    players = players.join(triggers.add_prefix("outcome_"))

    t5 = {"train_stayers": round(cutoff, 4), "all_eligible_stayers_for_comparison": round(pooled, 4)}
    summary = summarise(players, s, eval_cfg["n_splits"], t5)
    return clock, players, summary


def write(clock: pd.DataFrame, players: pd.DataFrame, summary: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    aligned(clock).to_parquet(ALIGNED, index=False)
    players.rename_axis("player_id").reset_index().to_parquet(SPLITS, index=False)
    SUMMARY.write_text(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    eval_cfg = load_config(MODEL_PARAMS)["evaluation"]
    thresholds = load_config(markers.THRESHOLDS_PATH)["thresholds"]
    gap = load_config()["session_gap_minutes"]
    bets = pd.read_parquet(BETS_GBP)
    print(f"bets: {len(bets):,} | players: {bets['player_id'].nunique():,}")

    clock, players, summary = build(bets, eval_cfg, thresholds, gap)
    write(clock, players, summary)

    p = summary["players"]
    print(f"cohort: {p['cohort']:,} players ({p['cohort_stayed']:,} stayed) | train {p['train']:,} | "
          f"test {p['test']:,} | folds {p['per_fold']} | left-censored {p['left_censored']}")
    for name in ("stayed", "any rule"):
        b = summary["balance_cohort"][name]
        print(f"  {name}: train {b['rate_train']:.1%} | test {b['rate_test']:.1%} | gap {b['gap_train_test_pp']} pp")
    for path in (ALIGNED, SPLITS, SUMMARY):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
