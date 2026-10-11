"""Player-aligned prediction points and a stratified, player-grouped split (Objective 4).

The split is made **before** any labelling. The final risk label will be
triangulated from DBSCAN, fitted on the training players only, and the
regulatory triggers T1-T5. Here the triggers are only a hint, used to stratify
and to check balance.

Three pieces:

1. **A player-aligned clock.** ``align_time`` replaces calendar time with
   ``t_rel``, the time since the player's first bet. It also adds ``day`` (the
   1-based player-relative 24 h day) and ``active_day`` (k: this is the player's
   k-th day with a bet). ETH amounts were converted to GBP at each bet's
   calendar day beforehand, so dropping the calendar loses nothing the
   pipeline needs.
2. **Prediction points (landmarks) on an activity clock.** One row per player x
   the end of their k-th active day. The row's features may use only
   ``bets_before`` (days up to the landmark day). Its label uses only
   ``bets_after`` (the next h elapsed days).
   - Counting days with a bet, not elapsed days, compares players at the same
     stage of play. Returning players are sporadic: the 3rd active day falls on
     elapsed day 6 at the median, but day 67 or later for 10% of them. Sándor &
     Bakó (2024) [#14] count days the same way.
   - The horizons stay in elapsed days, so "£500 in 30 days" keeps its meaning.
3. **One player-level train/test assignment and CV folds**, stratified on the
   player's full-history trigger pattern (t1..t5). Every rule is a boolean
   function of the triggers, so this balances all of them at once. Every row
   inherits its player's set and fold, so no player is on both sides.

Andersson et al. (2025) [#2] is reproduced as its own design. One row per player
carries the full-history label. Test players keep their full history, and the
training variants drop each player's bets in the last 30/60/90 days before
their own last bet (``truncate_recent``, after the authors'
``03_truncate_activity`` SQL: ``timestamp <= max_timestamp - INTERVAL``).

Left-censoring: players whose first bet falls within ``left_censor_days`` of
the data start may have gambled before it (Etheroll was already live; Dice2Win
opened 2018-09-07). They are flagged, and left out of the landmark rows by
default.

Writes:
    data/interim/bets_aligned.parquet   bets on the aligned clock, no calendar times
    data/processed/splits.parquet       one row per player: set, fold, strat_key,
                                        full-history t1..t5, flags
    data/processed/landmarks.parquet    one row per player x k: landmark_day, set,
                                        fold, h<h>__complete/returned/t1..t5
    reports/04_splits_summary.json      sizes, positives and balance

Usage:
    python -m src.evaluation.split
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.features.common import DAY, PROCESSED_DIR, PROJECT_ROOT, index_bets, load_config, observed_days
from src.labelling import markers

MODEL_PARAMS = PROJECT_ROOT / "config" / "model_params.yaml"
BETS_GBP = PROJECT_ROOT / "data" / "interim" / "clean_bets_gbp.parquet"
ALIGNED = PROJECT_ROOT / "data" / "interim" / "bets_aligned.parquet"
SPLITS = PROCESSED_DIR / "splits.parquet"
LANDMARKS = PROCESSED_DIR / "landmarks.parquet"
SUMMARY = PROJECT_ROOT / "reports" / "04_splits_summary.json"

# An artificial start for the aligned clock, not a real date. to_clock() puts
# every player's first bet here so that the calendar-based helpers in
# features/common.py and labelling/markers.py, which only use time
# differences, run unchanged.
EPOCH = pd.Timestamp("2000-01-01")


def player_table(bets: pd.DataFrame, thresholds: dict, session_gap_minutes: float, left_censor_days: int) -> pd.DataFrame:
    """One row per player, from calendar time (before alignment).

    ``first_bet_time`` and ``observed_days`` (full days between the first bet
    and the end of the data) are for censoring and audit only, never features.
    ``t1``..``t5`` are the full-history triggers, as in ``markers.py``.
    """
    indexed = index_bets(bets, session_gap_minutes)
    first = indexed.groupby("player_id", sort=False)["first_bet_time"].first()
    table = pd.DataFrame(
        {
            "first_bet_time": first,
            "observed_days": observed_days(indexed),
            "left_censored": first < indexed["bet_time"].min() + pd.Timedelta(days=left_censor_days),
        }
    )
    f = markers.flags(markers.quantities(indexed, thresholds["long_session_minutes"]), thresholds)
    return table.join(f[markers.MARKERS]).sort_index()


def align_time(bets: pd.DataFrame) -> pd.DataFrame:
    """Bets on each player's own clock.

    Adds ``t_rel`` (time since the player's first bet), ``t_rel_minutes``,
    ``day`` (1-based 24 h day from the first bet) and ``active_day`` (k: the
    player's k-th day with a bet). Drops ``bet_time``, and ``payout_time``,
    which is unreliable (notebooks/00_preprocessing.ipynb, section 3.3).
    """
    df = bets.sort_values(["player_id", "bet_time"], kind="stable").reset_index(drop=True)
    t_rel = df["bet_time"] - df.groupby("player_id", sort=False)["bet_time"].transform("min")
    out = df.drop(columns=["bet_time", "payout_time"], errors="ignore")
    out.insert(1, "t_rel", t_rel)
    out["t_rel_minutes"] = t_rel.dt.total_seconds() / 60
    out["day"] = (t_rel // DAY).astype("int64") + 1
    new_day = out.groupby("player_id", sort=False)["day"].diff().ne(0)
    out["active_day"] = new_day.astype("int64").groupby(out["player_id"], sort=False).cumsum()
    return out


def to_clock(aligned: pd.DataFrame) -> pd.DataFrame:
    """Aligned bets with an artificial ``bet_time = EPOCH + t_rel`` (not a date)."""
    return aligned.assign(bet_time=EPOCH + aligned["t_rel"])


def landmarks(
    aligned: pd.DataFrame,
    players: pd.DataFrame,
    ks: list[int],
    horizons: list[int],
    exclude_left_censored: bool = True,
) -> pd.DataFrame:
    """One row per player x k, for every k in ``ks`` the player reaches.

    ``landmark_day`` is the player-relative day of their k-th active day. The
    prediction is made at the end of that day. ``h<h>__complete`` is True when
    the data covers the whole label window (days ``landmark_day + 1`` to
    ``landmark_day + h``).
    """
    rows = (
        aligned.loc[aligned["active_day"].isin(ks), ["player_id", "active_day", "day"]]
        .drop_duplicates(["player_id", "active_day"])
        .rename(columns={"active_day": "k", "day": "landmark_day"})
    )
    if exclude_left_censored:
        rows = rows[~rows["player_id"].map(players["left_censored"]).astype(bool)]
    rows = rows.sort_values(["player_id", "k"]).reset_index(drop=True)
    rows.insert(0, "row_id", np.arange(len(rows)))
    obs = rows["player_id"].map(players["observed_days"])
    for h in horizons:
        rows[f"h{h}__complete"] = (obs >= rows["landmark_day"] + h).to_numpy()
    return rows


def _slice(rows: pd.DataFrame, bets: pd.DataFrame, keep: Callable[[pd.Series, pd.Series], pd.Series]) -> pd.DataFrame:
    """Each row's share of ``bets``, by the row's landmark day, tagged with ``row_id``.

    Rows are taken one k at a time (at most one row per player), so a player's
    bets are copied once per row rather than joined against all their rows at once.
    """
    parts = []
    for _, r in rows.groupby("k", sort=True):
        r = r.set_index("player_id")
        lm = bets["player_id"].map(r["landmark_day"])
        mask = (lm.notna() & keep(bets["day"], lm)).to_numpy()
        part = bets.loc[mask]
        parts.append(part.assign(row_id=part["player_id"].map(r["row_id"]).to_numpy()))
    if not parts:
        return bets.iloc[:0].assign(row_id=pd.Series(dtype="int64"))
    return pd.concat(parts, ignore_index=True)


def bets_before(rows: pd.DataFrame, bets: pd.DataFrame) -> pd.DataFrame:
    """The bets a row's features may use: the player's days up to its landmark day."""
    return _slice(rows, bets, lambda day, lm: day <= lm)


def bets_after(rows: pd.DataFrame, bets: pd.DataFrame, h: int) -> pd.DataFrame:
    """The bets a row's label uses: the ``h`` days after its landmark day."""
    return _slice(rows, bets, lambda day, lm: (day > lm) & (day <= lm + h))


def window_triggers(rows: pd.DataFrame, indexed: pd.DataFrame, h: int, thresholds: dict) -> pd.DataFrame:
    """Triggers t1..t5 on each row's label window, as ``h<h>__returned`` and ``h<h>__t1``..``t5``.

    ``indexed`` is ``index_bets`` over each player's whole history, so day and
    session numbers do not restart at the landmark. Only complete rows are
    measured. Incomplete rows are NA. A complete row with no bets in the window
    has ``returned`` False and every trigger False.

    t5 (top 5% wagered) is a percentile, so its cutoff depends on who is
    measured: here it is computed per k, over the complete rows that bet in the
    window, before any split.
    """
    out = []
    for _, r in rows.groupby("k", sort=True):
        complete = r[r[f"h{h}__complete"]]
        window = bets_after(complete, indexed, h)
        f = pd.DataFrame(False, index=complete["player_id"].to_numpy(), columns=markers.MARKERS)
        if len(window):
            q = markers.quantities(window, thresholds["long_session_minutes"])
            f = markers.flags(q, thresholds)[markers.MARKERS].reindex(f.index, fill_value=False)
        f.insert(0, "returned", f.index.isin(window["player_id"].unique()))
        f.index = complete.index
        out.append(f.astype("boolean").reindex(r.index))  # incomplete rows -> NA
    return pd.concat(out).add_prefix(f"h{h}__").sort_index()


def truncate_recent(aligned: pd.DataFrame, days: int) -> pd.DataFrame:
    """Andersson et al.'s training truncation [#2]: keep each player's bets with
    ``t_rel <= (their last t_rel) - days``. A player active for ``days`` or less
    keeps nothing."""
    last = aligned.groupby("player_id", sort=False)["t_rel"].transform("max")
    return aligned.loc[aligned["t_rel"] <= last - pd.Timedelta(days=days)]


def stratify_key(triggers: pd.DataFrame, min_group: int) -> pd.Series:
    """Stratification key from the t1..t5 pattern, e.g. ``"10110"``.

    A pattern with fewer than ``min_group`` players falls back to its number of
    triggers (``"n3"``). If that group is still too small, it falls back to
    ``"any"`` or ``"none"``.
    """
    t = triggers[markers.MARKERS].astype(bool)
    n = t.sum(axis=1)
    key = t.astype(int).astype(str).agg("".join, axis=1)
    for fallback in ("n" + n.astype(str), pd.Series(np.where(n > 0, "any", "none"), index=t.index)):
        small = key.map(key.value_counts()) < min_group
        key = key.where(~small, fallback)
    left = key.value_counts()
    if (left < min_group).any():
        raise ValueError(f"strata smaller than {min_group} remain: {left[left < min_group].to_dict()}")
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


def rule_labels(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Every label built from a t1..t5 block (columns ``<prefix>t1``..``<prefix>t5``).

    Returns the five triggers, every ``markers.RULES`` rule, ``any rule`` (their
    union) and ``any trigger``. A row with any NA trigger gets NA throughout.
    """
    t = df[[f"{prefix}{m}" for m in markers.MARKERS]].copy()
    t.columns = markers.MARKERS
    na = t.isna().any(axis=1)
    t = t.fillna(False).astype(bool)
    out = t.copy()
    for name, rule in markers.RULES.items():
        out[name] = rule(t)
    out["any rule"] = out[list(markers.RULES)].any(axis=1)
    out["any trigger"] = t.any(axis=1)
    out = out.astype("boolean")
    out[na.to_numpy()] = pd.NA
    return out


def positive_rates(labels: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """Share of positives per label (rows) in each part (columns): all, train,
    test and every training fold. NA labels are left out."""
    lab = labels.astype("Float64")
    cols = {"all": lab.mean()}
    for name, g in lab.groupby(parts["set"].to_numpy()):
        cols[name] = g.mean()
    train = parts["set"].eq("train").to_numpy()
    for fold, g in lab[train].groupby(parts.loc[train, "fold"].to_numpy()):
        cols[f"fold {fold}"] = g.mean()
    return pd.DataFrame(cols).astype(float)


def _balance(labels: pd.DataFrame, parts: pd.DataFrame) -> dict:
    """Counts and rates per label, with the train-test and fold-to-fold gaps."""
    rates = positive_rates(labels, parts)
    folds = [c for c in rates.columns if c.startswith("fold")]
    out = {}
    for name in labels.columns:
        x = labels[name]
        ok = x.notna().to_numpy()
        out[name] = {
            "n": int(ok.sum()),
            "positives": int(x[ok].sum()),
            "positives_train": int(x[ok & parts["set"].eq("train").to_numpy()].sum()),
            "positives_test": int(x[ok & parts["set"].eq("test").to_numpy()].sum()),
            "rate_train": round(float(rates.loc[name, "train"]), 4),
            "rate_test": round(float(rates.loc[name, "test"]), 4),
            "gap_train_test_pp": round(float(abs(rates.loc[name, "train"] - rates.loc[name, "test"]) * 100), 2),
            "fold_spread_pp": round(float((rates.loc[name, folds].max() - rates.loc[name, folds].min()) * 100), 2),
        }
    return out


def summarise(players: pd.DataFrame, rows: pd.DataFrame, split_cfg: dict, n_splits: int, horizons: list[int]) -> dict:
    full = _balance(rule_labels(players), players)
    by_k = {}
    for k, r in rows.groupby("k", sort=True):
        by_k[f"k{k}"] = {"rows": int(len(r)), "landmark_day_median": float(r["landmark_day"].median())}
        for h in horizons:
            by_k[f"k{k}"][f"h{h}"] = _balance(rule_labels(r, f"h{h}__"), r)
            by_k[f"k{k}"][f"h{h}"]["returned"] = int(r[f"h{h}__returned"].sum())
    gaps = [v["gap_train_test_pp"] for v in full.values()]
    return {
        "seed": split_cfg["seed"],
        "test_size": split_cfg["test_size"],
        "n_splits": n_splits,
        "players": {
            "all": int(len(players)),
            "train": int(players["set"].eq("train").sum()),
            "test": int(players["set"].eq("test").sum()),
            "per_fold": {int(k): int(v) for k, v in players.loc[players["set"].eq("train"), "fold"].value_counts().sort_index().items()},
            "left_censored": int(players["left_censored"].sum()),
        },
        "strata": {str(k): int(v) for k, v in players["strat_key"].value_counts().items()},
        "full_history": full,
        "full_history_max_gap_train_test_pp": max(gaps),
        "andersson_players_with_history": {
            str(g): {
                "all": int(players[f"andersson__has_history_{g}"].sum()),
                "train": int((players[f"andersson__has_history_{g}"] & players["set"].eq("train")).sum()),
            }
            for g in split_cfg["andersson_truncation_days"]
        },
        "landmarks": by_k,
    }


def build(bets: pd.DataFrame, eval_cfg: dict, thresholds: dict, session_gap_minutes: float):
    """Aligned bets, the player table (with set and fold), the landmark rows and the summary."""
    s = eval_cfg["split"]
    players = player_table(bets, thresholds, session_gap_minutes, s["left_censor_days"])
    players["strat_key"] = stratify_key(players, s["min_group"])
    players = players.join(assign_splits(players["strat_key"], s["test_size"], eval_cfg["n_splits"], s["seed"]))

    aligned = align_time(bets)
    for g in s["andersson_truncation_days"]:
        kept = truncate_recent(aligned, g)["player_id"].unique()
        players[f"andersson__has_history_{g}"] = players.index.isin(kept)

    rows = landmarks(aligned, players, s["landmarks_active_days"], s["horizons_days"], s["exclude_left_censored"])
    rows = rows.join(players[["set", "fold"]], on="player_id")
    indexed = index_bets(to_clock(aligned), session_gap_minutes)
    for h in s["horizons_days"]:
        rows = rows.join(window_triggers(rows, indexed, h, thresholds))

    summary = summarise(players, rows, s, eval_cfg["n_splits"], s["horizons_days"])
    return aligned, players, rows, summary


def write(aligned: pd.DataFrame, players: pd.DataFrame, rows: pd.DataFrame, summary: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    aligned.to_parquet(ALIGNED, index=False)
    players.rename_axis("player_id").reset_index().to_parquet(SPLITS, index=False)
    rows.to_parquet(LANDMARKS, index=False)
    SUMMARY.write_text(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    eval_cfg = load_config(MODEL_PARAMS)["evaluation"]
    thresholds = load_config(markers.THRESHOLDS_PATH)["thresholds"]
    gap = load_config()["session_gap_minutes"]
    bets = pd.read_parquet(BETS_GBP)
    print(f"bets: {len(bets):,} | players: {bets['player_id'].nunique():,}")

    aligned, players, rows, summary = build(bets, eval_cfg, thresholds, gap)
    write(aligned, players, rows, summary)

    p = summary["players"]
    print(f"players: train {p['train']:,} | test {p['test']:,} | folds {p['per_fold']} | left-censored {p['left_censored']}")
    print(f"full history, largest train-test gap: {summary['full_history_max_gap_train_test_pp']} pp")
    for k, v in summary["landmarks"].items():
        print(f"  {k}: {v['rows']:,} rows | " + " | ".join(
            f"h{h}: {v[f'h{h}']['any rule']['positives']} any-rule positives" for h in eval_cfg["split"]["horizons_days"]
        ))
    for path in (ALIGNED, SPLITS, LANDMARKS, SUMMARY):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
