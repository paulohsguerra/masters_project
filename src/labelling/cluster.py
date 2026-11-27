"""DBSCAN on the outcome window: is there a distinct group of risky players,
and does it line up with the rule label? (Objective 2, C1)

This is part of step 2 of the pipeline in ``src/evaluation/split.py``: it is
fitted to data, so it uses training players only. Its result is reported, not
used as the SVM's label or input; ``src/models/semi_supervised.py`` refits it to
test the proposal's semi-supervised labels, and finds they lower PRAUC.

1. **Who.** Cohort players in the training set who stayed. A player who did
   not stay has no outcome bets, so no clustering features; Sándor & Bakó
   (2024) [#14] do not cluster them either. Test players are never read here.
2. **Features.** #14's 8 clustering inputs (``FEATURES``) over each player's
   outcome window (active days 4-10 inside the 21-day sample), in ETH:

   * ``ngames``: log10 of bets;
   * ``ndays``: active days;
   * ``session_per_day``: sessions per active day. A session ends after more
     than ``session_gap_minutes`` without a bet, counted inside the window;
   * ``pwin_median``, ``pwin_width``: median and range of win probability, %;
   * ``bet_max_log10``, ``bet_mean_log10``: largest and mean log10 stake;
   * ``payout_total``: net payout (payouts - stakes).

   ``dbscan.features`` in ``config/model_params.yaml`` picks which of them are
   clustered (all 8 by default).
3. **Standardise.** z-scores fitted on these players, as #14's ``scale()``.
4. **Cluster.** ``min_samples`` is ``min_samples_per_feature`` x the number of
   features (Schubert et al., 2017); ``eps: knee`` takes the knee of the
   sorted k-distance curve (Ester et al., 1996), with k = ``min_samples``.
   Kinds: ``core`` (at least ``min_samples`` players, themselves included,
   within ``eps``), ``border`` (within ``eps`` of a core player, but not core)
   or ``noise`` (neither).
5. **Checks.** The rule label is not used to fit anything. The summary
   cross-tabulates every trigger and the rule against the kinds, repeats the
   fit over a grid of ``min_samples`` and ``eps`` (sensitivity), and refits
   without each CV fold (stability).

Writes:
    data/processed/clusters.parquet     one row per training stayer: the 8
                                        features, their z-scores, ``cluster``,
                                        ``kind`` and ``k_distance``
    reports/04_cluster_summary.json     the scaler, the fit, the rule overlay,
                                        the sensitivity grid and the fold stability

Usage:
    python -m src.labelling.cluster
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.evaluation import split
from src.features.common import PROCESSED_DIR, PROJECT_ROOT, load_config

CLUSTERS = PROCESSED_DIR / "clusters.parquet"
SUMMARY = PROJECT_ROOT / "reports" / "04_cluster_summary.json"

FEATURES = [
    "ngames",
    "ndays",
    "session_per_day",
    "pwin_median",
    "pwin_width",
    "bet_max_log10",
    "bet_mean_log10",
    "payout_total",
]
KINDS = ["core", "border", "noise"]
BET_COLUMNS = ["player_id", "t_rel_minutes", "active_day", "window", "bet_size", "payout_size", "success_probability"]


def training_stayers(players: pd.DataFrame) -> pd.Index:
    """Cohort players in the training set who stayed: the players clustered."""
    return players.index[players["cohort"] & players["set"].eq("train") & players["stayed"]]


def features(aligned: pd.DataFrame, ids: pd.Index, session_gap_minutes: float) -> pd.DataFrame:
    """``FEATURES`` over the outcome window of ``ids``, one row per player.

    A session break is a bet followed by more than ``session_gap_minutes``
    without a bet *inside the window*, so sessions = breaks + 1. Players with
    no outcome bets are absent.
    """
    out = aligned[aligned["window"].eq("outcome") & aligned["player_id"].isin(ids)]
    out = out.sort_values(["player_id", "t_rel_minutes"], kind="stable")
    gap_next = out.groupby("player_id", sort=False)["t_rel_minutes"].shift(-1) - out["t_rel_minutes"]
    out = out.assign(
        pwin=out["success_probability"] * 100,
        log10_bet=np.log10(out["bet_size"]),
        payout_value=out["payout_size"] - out["bet_size"],
        session_break=gap_next > session_gap_minutes,
    )
    g = out.groupby("player_id", sort=False)
    ndays = g["active_day"].nunique()
    f = pd.DataFrame(
        {
            "ngames": np.log10(g.size()),
            "ndays": ndays,
            "session_per_day": (g["session_break"].sum() + 1) / ndays,
            "pwin_median": g["pwin"].median(),
            "pwin_width": g["pwin"].max() - g["pwin"].min(),
            "bet_max_log10": g["log10_bet"].max(),
            "bet_mean_log10": g["log10_bet"].mean(),
            "payout_total": g["payout_value"].sum(),
        }
    )
    return f[FEATURES].sort_index().rename_axis("player_id")


def standardise(x: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """z-scores (population SD), fitted on ``x``."""
    scaler = StandardScaler().fit(x)
    return pd.DataFrame(scaler.transform(x), index=x.index, columns=x.columns), scaler


def k_distance(z: np.ndarray, k: int) -> np.ndarray:
    """Each point's distance to its k-th nearest neighbour, counting itself.

    DBSCAN's ``min_samples`` also counts the point itself, so with k =
    ``min_samples`` a point is core when its k-distance <= eps. A point whose
    k-distance *is* eps (the knee itself) can fall either side by rounding.
    """
    return NearestNeighbors(n_neighbors=k).fit(z).kneighbors(z)[0][:, -1]


def knee(sorted_d: np.ndarray) -> int:
    """Index of the knee of an increasing curve: the point furthest below the
    straight line from its first to its last point, both axes scaled to [0, 1]."""
    span = sorted_d[-1] - sorted_d[0]
    if len(sorted_d) < 3 or span == 0:
        return 0
    x = np.linspace(0, 1, len(sorted_d))
    y = (sorted_d - sorted_d[0]) / span
    return int(np.argmax(x - y))


def choose_eps(kdist: np.ndarray, eps: float | str) -> float:
    """``eps`` from the config: a number, or ``"knee"``."""
    if eps == "knee":
        d = np.sort(kdist)
        return float(d[knee(d)])
    return float(eps)


def fit(z: np.ndarray, eps: float, min_samples: int, metric: str) -> pd.DataFrame:
    """DBSCAN labels (``cluster``, -1 = noise) and each point's ``kind``."""
    db = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit(z)
    core = np.zeros(len(z), dtype=bool)
    core[db.core_sample_indices_] = True
    kind = np.select([core, db.labels_ == -1], ["core", "noise"], default="border")
    return pd.DataFrame({"cluster": db.labels_, "kind": kind})


def run_dbscan(
    x: pd.DataFrame, cfg: dict, min_samples: int | None = None, eps_factor: float = 1.0
) -> tuple[pd.DataFrame, dict]:
    """Standardise, choose eps and fit, all on ``x``. Returns one row per player
    (z-scores, k-distance, cluster, kind) and the fitted parameters.

    ``min_samples`` defaults to ``min_samples_per_feature`` x the columns of ``x``.
    """
    ms = cfg["min_samples_per_feature"] * x.shape[1] if min_samples is None else min_samples
    z, scaler = standardise(x)
    kdist = k_distance(z.to_numpy(), ms)
    eps = choose_eps(kdist, cfg["eps"]) * eps_factor
    out = fit(z.to_numpy(), eps, ms, cfg["metric"]).set_index(x.index)
    out = z.add_prefix("z_").join(out).assign(k_distance=kdist)
    params = {"min_samples": ms, "eps": eps, "eps_rule": cfg["eps"], "metric": cfg["metric"], "scaler": scaler}
    return out, params


def describe(kind: pd.Series, cluster: pd.Series) -> dict:
    sizes = cluster[cluster >= 0].value_counts().sort_index()
    return {
        "n_clusters": int(len(sizes)),
        "cluster_sizes": {int(k): int(v) for k, v in sizes.items()},
        "largest_cluster_share": round(float(sizes.max() / len(kind)), 4) if len(sizes) else 0.0,
        "kinds": {k: int(kind.eq(k).sum()) for k in KINDS},
        "noise_share": round(float(kind.eq("noise").mean()), 4),
    }


def sensitivity(x: pd.DataFrame, cfg: dict, flagged: pd.Series) -> list[dict]:
    """Cluster count and noise for every ``min_samples`` x eps factor in the
    config grid, with ``min_samples`` = each multiple x the number of features
    and eps = factor x that ``min_samples``'s knee. ``flagged`` is the rule
    label, shown against noise for reading only."""
    rows = []
    for per_feature in cfg["sensitivity"]["min_samples_per_feature"]:
        ms = per_feature * x.shape[1]
        for factor in cfg["sensitivity"]["eps_factors"]:
            out, params = run_dbscan(x, cfg, min_samples=ms, eps_factor=factor)
            noise = out["kind"].eq("noise")
            rows.append(
                {"min_samples": ms, "eps_factor": factor, "eps": round(params["eps"], 4)}
                | describe(out["kind"], out["cluster"])
                | {
                    "flagged_share_of_noise": round(float(flagged[noise].mean()), 4) if noise.any() else None,
                    "noise_share_of_flagged": round(float(noise[flagged].mean()), 4),
                }
            )
    return rows


def overlay(kind: pd.Series, lab: pd.DataFrame) -> dict:
    """For every label and every kind: players, flagged players, the flagged
    share, and the kind's share of all flagged players."""
    out = {}
    for name in lab.columns:
        flagged = lab[name].astype(bool)
        out[name] = {
            k: {
                "players": int(kind.eq(k).sum()),
                "flagged": int((flagged & kind.eq(k)).sum()),
                "rate": round(float(flagged[kind.eq(k)].mean()), 4) if kind.eq(k).any() else None,
                "share_of_flagged": round(float(kind[flagged].eq(k).mean()), 4) if flagged.any() else None,
            }
            for k in KINDS
        } | {"flagged_total": int(flagged.sum())}
    return out


def jaccard(a: pd.Series, b: pd.Series) -> float:
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 1.0


def fold_stability(x: pd.DataFrame, folds: pd.Series, cfg: dict, kind: pd.Series) -> list[dict]:
    """Refit (scaler included) without each CV fold, and compare its noise
    players with the full fit on the players both fits saw."""
    rows = []
    for f in sorted(folds.unique()):
        keep = folds.index[folds.ne(f)]
        out, p = run_dbscan(x.loc[keep], cfg)
        noise = out["kind"].eq("noise")
        rows.append(
            {
                "fold_left_out": int(f),
                "players": int(len(keep)),
                "eps": round(p["eps"], 4),
                "noise_share": round(float(noise.mean()), 4),
                "noise_jaccard_vs_full_fit": round(jaccard(kind.loc[keep].eq("noise"), noise), 4),
            }
        )
    return rows


def build(aligned: pd.DataFrame, players: pd.DataFrame, params: dict, session_gap_minutes: float):
    """The player table (features, z-scores, cluster, kind, k-distance) and the
    summary. ``params`` is the whole ``config/model_params.yaml``."""
    cfg = params["dbscan"]
    unknown = set(cfg["features"]) - set(FEATURES)
    if unknown:
        raise ValueError(f"dbscan.features names columns that are not clustering features: {sorted(unknown)}")
    ids = training_stayers(players)
    x = features(aligned, ids, session_gap_minutes)[cfg["features"]]
    if len(x) != len(ids):
        raise ValueError(f"{len(ids) - len(x)} training stayers have no outcome bets")

    out, p = run_dbscan(x, cfg)
    table = x.join(out)
    lab = split.labels(players.loc[x.index]).drop(columns="stayed")
    train = players[players["cohort"] & players["set"].eq("train")]
    summary = {
        "players": {
            "train_cohort": int(len(train)),
            "train_stayed": int(len(ids)),
            "train_not_stayed_not_clustered": int(len(train) - len(ids)),
        },
        "features": list(x.columns),
        "session_gap_minutes": session_gap_minutes,
        "scaler": {
            "mean": dict(zip(x.columns, np.round(p["scaler"].mean_, 6).tolist())),
            "sd": dict(zip(x.columns, np.round(p["scaler"].scale_, 6).tolist())),
        },
        "fit": {k: round(v, 4) if isinstance(v, float) else v for k, v in p.items() if k != "scaler"}
        | describe(out["kind"], out["cluster"]),
        "rule_overlay": overlay(out["kind"], lab),
        "sensitivity": sensitivity(x, cfg, lab["rule"].astype(bool)),
        "fold_stability": fold_stability(x, players.loc[x.index, "fold"], cfg, out["kind"]),
    }
    return table, summary


def write(table: pd.DataFrame, summary: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_parquet(CLUSTERS, index=False)
    SUMMARY.write_text(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    params = load_config(split.MODEL_PARAMS)
    gap = load_config()["session_gap_minutes"]
    players = pd.read_parquet(split.SPLITS).set_index("player_id")
    aligned = pd.read_parquet(split.ALIGNED, columns=BET_COLUMNS)

    table, summary = build(aligned, players, params, gap)
    write(table, summary)

    f, rule = summary["fit"], summary["rule_overlay"]["rule"]["noise"]
    print(f"training stayers clustered: {len(table):,} on {len(summary['features'])} features | "
          f"min_samples {f['min_samples']}, eps {f['eps']:.3f}")
    print(f"  {f['n_clusters']} cluster(s), kinds {f['kinds']} | the rule flags {rule['rate']:.1%} of noise, "
          f"which holds {rule['share_of_flagged']:.1%} of the flagged")
    stab = [r["noise_jaccard_vs_full_fit"] for r in summary["fold_stability"]]
    print(f"  noise Jaccard across folds {min(stab):.2f}-{max(stab):.2f}")
    for path in (CLUSTERS, SUMMARY):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
