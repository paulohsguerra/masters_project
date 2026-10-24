"""An unusualness score for every training stayer: the mean distance to their k
nearest other training stayers on the outcome-window features (Objective 2).

Why a score and not clusters: ``src/labelling/cluster.py`` and
``notebooks/03_cluster.ipynb`` find no distinct clusters in these players.
Ordinary and heavy play form one continuum, and every split that appeared
also appeared in null data with no clusters. DBSCAN's density criterion
thresholds each player's k-distance at ``eps`` (a player is core when it is at
most ``eps``); this keeps the whole ranking instead of one cut.

* **Players.** The training stayers clustered in ``clusters.parquet``. Players
  who did not stay have no outcome window, so no score (#14 makes them
  negatives). Test players are not scored; ``knn_score`` can score new players
  against the training players if a later step needs it.
* **Features.** One score per named feature set in ``config/model_params.yaml``
  (``unusualness.feature_sets``, names from ``clustering.feature_sets``), each
  z-scored on these players. Round 1 uses #14's 8 (``full``), which rank the
  rule-flagged players better than ``03``'s round 4 and do not use the rules'
  inputs; round 2 uses the 4 of ``03``'s round 3 (``reduced``), without the
  collinear features.
* **Score.** The mean Euclidean distance to the k nearest *other* players,
  with k = ``k_per_feature`` x the number of features (as DBSCAN's
  ``min_samples``)
  (Angiulli & Pizzuti, 2002; Ramaswamy et al., 2000 use the k-th distance
  alone). A player is not their own neighbour, so a training player and a new
  player scored against the training players are measured the same way.
* **No direction.** A player can be unusual for playing a lot, betting big,
  winning big or betting rarely at odd odds. The rules give the direction; the
  score says how far from typical play a player is.

The rule labels are not used to compute anything; the summary only measures
how the score ranks them.

Writes:
    data/processed/unusualness.parquet   one row per training stayer; per
                                         feature set, ``score_<set>``,
                                         ``percentile_<set>`` (0-100) and
                                         ``decile_<set>`` (1 = most typical,
                                         10 = most unusual)
    reports/06_unusualness_summary.json  per feature set: the settings, the
                                         score's spread, its agreement with
                                         every rule label, the rules by decile,
                                         k sensitivity and the stability across
                                         folds; and how the scores compare

Usage:
    python -m src.labelling.unusualness
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.evaluation import split
from src.features.common import PROCESSED_DIR, PROJECT_ROOT, load_config
from src.labelling import cluster

UNUSUALNESS = PROCESSED_DIR / "unusualness.parquet"
SUMMARY = PROJECT_ROOT / "reports" / "06_unusualness_summary.json"


def knn_score(z_ref: np.ndarray, k: int, z_query: np.ndarray | None = None) -> np.ndarray:
    """Mean distance from each point to its k nearest points in ``z_ref``.

    Without ``z_query``, the points of ``z_ref`` are scored and none is its own
    neighbour (``kneighbors()`` without ``X``). With ``z_query``, new points are
    scored against ``z_ref``.
    """
    nn = NearestNeighbors(n_neighbors=k).fit(z_ref)
    dist = nn.kneighbors()[0] if z_query is None else nn.kneighbors(z_query)[0]
    return dist.mean(axis=1)


def score(x: pd.DataFrame, k: int) -> pd.Series:
    """z-score ``x`` (fitted on ``x``) and score every row against the others."""
    z = cluster.standardise(x)[0]
    return pd.Series(knn_score(z.to_numpy(), k), index=x.index, name="score")


def deciles(s: pd.Series) -> pd.Series:
    """1 = the most typical tenth of players, 10 = the most unusual."""
    return pd.qcut(s.rank(method="first"), 10, labels=range(1, 11)).astype(int).rename("decile")


def agreement(s: pd.Series, lab: pd.DataFrame, top_share: float) -> dict:
    """How the score ranks each rule label: AUC, PRAUC (with the base rate a
    random score would get), and the flagged share among the most unusual."""
    top = s >= s.quantile(1 - top_share)
    out = {}
    for name in lab.columns:
        y = lab[name].astype(bool)
        if y.nunique() < 2:
            continue
        out[name] = {
            "flagged": int(y.sum()),
            "base_rate": round(float(y.mean()), 4),
            "auc": round(float(roc_auc_score(y, s)), 4),
            "prauc": round(float(average_precision_score(y, s)), 4),
            "flagged_share_of_top": round(float(y[top].mean()), 4),
            "top_share_of_flagged": round(float(top[y].mean()), 4),
        }
    return out


def by_decile(s: pd.Series, lab: pd.DataFrame) -> pd.DataFrame:
    """Share flagged by each label in each score decile."""
    return lab.astype(float).groupby(deciles(s)).mean()


def top_jaccard(a: pd.Series, b: pd.Series, top_share: float) -> float:
    ta, tb = a >= a.quantile(1 - top_share), b >= b.quantile(1 - top_share)
    return float((ta & tb).sum() / (ta | tb).sum())


def k_sensitivity(x: pd.DataFrame, ks: list[int], top_share: float, base: pd.Series, flagged: pd.Series) -> list[dict]:
    """The score for every k in ``ks``, against the chosen k's score and one
    rule label."""
    rows = []
    for k in ks:
        s = score(x, k)
        rows.append(
            {
                "k": k,
                "spearman_with_chosen_k": round(float(spearmanr(s, base).statistic), 4),
                "top_jaccard_with_chosen_k": round(top_jaccard(s, base, top_share), 4),
                "auc": round(float(roc_auc_score(flagged, s)), 4),
                "prauc": round(float(average_precision_score(flagged, s)), 4),
            }
        )
    return rows


def fold_stability(x: pd.DataFrame, folds: pd.Series, k: int, top_share: float, base: pd.Series) -> list[dict]:
    """Refit the score (scaler included) without each CV fold, and compare it
    with the full fit on the players both fits scored."""
    rows = []
    for f in sorted(folds.unique()):
        keep = folds.index[folds.ne(f)]
        s = score(x.loc[keep], k)
        rows.append(
            {
                "fold_left_out": int(f),
                "players": int(len(keep)),
                "spearman_with_full_fit": round(float(spearmanr(s, base.loc[keep]).statistic), 4),
                "top_jaccard_with_full_fit": round(top_jaccard(s, base.loc[keep], top_share), 4),
            }
        )
    return rows


def score_round(x: pd.DataFrame, k: int, cfg: dict, lab: pd.DataFrame, folds: pd.Series) -> tuple[pd.Series, dict]:
    """One feature set's score and its summary."""
    s = score(x, k)
    return s, {
        "features": list(x.columns),
        "k": k,
        "score_quantiles": {f"p{int(q * 100)}": round(float(s.quantile(q)), 4) for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)},
        "agreement": agreement(s, lab, cfg["top_share"]),
        "flagged_by_decile": {name: {int(d): round(float(v), 4) for d, v in col.items()} for name, col in by_decile(s, lab).items()},
        "k_sensitivity": k_sensitivity(x, cfg["k_sensitivity"], cfg["top_share"], s, lab["any rule"]),
        "fold_stability": fold_stability(x, folds, k, cfg["top_share"], s),
    }


def build(clusters: pd.DataFrame, players: pd.DataFrame, params: dict):
    """The player table (per feature set: score, percentile, decile) and the
    summary. ``clusters`` is ``clusters.parquet`` indexed by player."""
    cfg = params["unusualness"]
    ids = clusters.index
    lab = split.labels(players.loc[ids]).drop(columns="stayed").astype(bool)
    folds = players.loc[ids, "fold"]

    table = pd.DataFrame(index=ids)
    rounds = {}
    for name in cfg["feature_sets"]:
        cols = params["clustering"]["feature_sets"][name]
        s, rounds[name] = score_round(clusters[cols], cfg["k_per_feature"] * len(cols), cfg, lab, folds)
        table[f"score_{name}"] = s
        table[f"percentile_{name}"] = s.rank(pct=True) * 100
        table[f"decile_{name}"] = deciles(s)

    summary = {
        "players": int(len(ids)),
        "top_share": cfg["top_share"],
        "rounds": rounds,
        "comparison": {
            f"{a} vs {b}": {
                "spearman": round(float(spearmanr(table[f"score_{a}"], table[f"score_{b}"]).statistic), 4),
                "top_jaccard": round(top_jaccard(table[f"score_{a}"], table[f"score_{b}"], cfg["top_share"]), 4),
            }
            for a, b in itertools.combinations(cfg["feature_sets"], 2)
        },
    }
    return table, summary


def write(table: pd.DataFrame, summary: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.rename_axis("player_id").reset_index().to_parquet(UNUSUALNESS, index=False)
    SUMMARY.write_text(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    params = load_config(split.MODEL_PARAMS)
    clusters = pd.read_parquet(cluster.CLUSTERS).set_index("player_id")
    players = pd.read_parquet(split.SPLITS).set_index("player_id")

    table, summary = build(clusters, players, params)
    write(table, summary)

    print(f"scored {summary['players']:,} training stayers")
    for i, (name, r) in enumerate(summary["rounds"].items(), 1):
        a, stab = r["agreement"]["any rule"], r["fold_stability"]
        print(f"round {i} [{name}] {len(r['features'])} features, k = {r['k']} | any rule: AUC {a['auc']:.2f}, "
              f"PRAUC {a['prauc']:.2f} (base rate {a['base_rate']:.2f}); {a['flagged_share_of_top']:.0%} of the top "
              f"{summary['top_share']:.0%} flagged | folds: Spearman {min(x['spearman_with_full_fit'] for x in stab):.2f}-"
              f"{max(x['spearman_with_full_fit'] for x in stab):.2f}")
    for name, c in summary["comparison"].items():
        print(f"{name}: Spearman {c['spearman']:.2f}, top {summary['top_share']:.0%} Jaccard {c['top_jaccard']:.2f}")
    for path in (UNUSUALNESS, SUMMARY):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
