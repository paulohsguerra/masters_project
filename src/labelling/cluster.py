"""Clustering on Sándor & Bakó's clustering features over the outcome window
(Objective 2): #14's trimmed k-means as the baseline, then DBSCAN.

This is part of step 2 of the pipeline in ``src/evaluation/split.py``: it is
fitted to data, so it uses training players only.

1. **Who.** Cohort players in the training set who stayed. A player who did
   not stay has no outcome bets, so they have no clustering features; #14 gives
   them ``label_addict = FALSE`` and does not cluster them either. Test players
   are never read here.
2. **Features.** #14's 8 clustering inputs (``sandor_bako.CLUSTER_FEATURES``)
   over each player's outcome window (active days 4-10 inside the 21-day
   sample), computed by ``sandor_bako.cluster_features`` on the aligned bets.
   Bets stay in ETH, as in the replication. Two choices differ from #14's code:

   * a session ends after more than ``session_gap_minutes`` without a bet and
     is counted inside the window. #14's code also counts the gap after the
     window's last bet, and drops each player's last bet in the sample;
   * a day is an active day, which is #14's UTC date with a bet.

   Round 4 adds four features on the length of play and the value of bets over
   the same window (``play_features``), and reuses #14's ``ndays``.

3. **Standardise.** z-scores fitted on these players, as #14's ``scale()``
   (which divides by the sample SD, not the population SD: every feature is
   scaled by the same factor, so neither method's result changes). A z-score
   depends on its own column only, so every round uses the same z-scores.
4. **Cluster**, once per round in ``config/model_params.yaml``
   (``clustering.rounds``), each a method on a named feature set:

   * ``kmeans`` (round 1, the baseline): #14's
     ``trimcluster::trimkmeans(k = 2, trim = .01, runs = 100)``
     (``trimmed_kmeans``). The 1% of players furthest from both centres are
     trimmed. #14 picks the intensive cluster by hand (``addict_clusters <-
     c(1)``); here it is the cluster with the higher median ``ngames``. Kinds:
     ``casual``, ``intensive``, ``trimmed`` (#14: ``label_addict = FALSE``).
   * ``dbscan``: ``min_samples`` is ``min_samples_per_feature`` x the number
     of features; ``eps: knee`` takes the knee of the sorted k-distance curve
     (Ester et al., 1996), with k = ``min_samples``. Kinds: ``core`` (at least
     ``min_samples`` players, themselves included, within ``eps``),
     ``border`` (within ``eps`` of a core player, but not core) or ``noise``
     (neither).

The trimmed k-means is checked against #14's own data and Tables 2 and 3 by
``python -m src.features.validate_sandor_bako``.

The rule labels are not used to fit anything. The summary only cross-tabulates
them against each result, for the overlays in ``notebooks/03_cluster.ipynb``.

Writes:
    data/processed/clusters.parquet     one row per training stayer: the 12
                                        features and their z-scores; per round,
                                        ``cluster_<round>`` and ``kind_<round>``
                                        (and ``k_distance_<round>`` for DBSCAN)
    reports/05_cluster_summary.json     the scaler; per round, its collinearity,
                                        fit, rule overlay, sensitivity and
                                        stability across folds; and how the
                                        rounds compare

Usage:
    python -m src.labelling.cluster
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.evaluation import split
from src.features import sandor_bako
from src.features.common import PROCESSED_DIR, PROJECT_ROOT, load_config

CLUSTERS = PROCESSED_DIR / "clusters.parquet"
SUMMARY = PROJECT_ROOT / "reports" / "05_cluster_summary.json"

FEATURES = sandor_bako.CLUSTER_FEATURES
# Round 4: length of play and value of bets (with #14's ``ndays``).
PLAY_FEATURES = ["bets_per_day_log10", "session_median_min_log10", "bet_gbp_mean_log10", "bet_gbp_sd_log10"]
ALL_FEATURES = FEATURES + PLAY_FEATURES
# Each method's kinds of player, from typical to out of the ordinary, and the
# kind it marks as out of the ordinary.
KINDS = {"kmeans": ["casual", "intensive", "trimmed"], "dbscan": ["core", "border", "noise"]}
HIGHLIGHT = {"kmeans": "intensive", "dbscan": "noise"}
BET_COLUMNS = [
    "player_id",
    "t_rel_minutes",
    "active_day",
    "window",
    "bet_size",
    "payout_size",
    "success_probability",
    "bet_size_gbp",
]


def training_stayers(players: pd.DataFrame) -> pd.Index:
    """Cohort players in the training set who stayed: the players clustered."""
    return players.index[players["cohort"] & players["set"].eq("train") & players["stayed"]]


def outcome_bets(aligned: pd.DataFrame, ids: pd.Index, session_gap_minutes: float) -> pd.DataFrame:
    """The outcome bets of ``ids``, with the columns ``sandor_bako.cluster_features`` reads.

    ``session_break`` marks a bet followed by more than ``session_gap_minutes``
    without a bet *inside the window*, so sessions = breaks + 1.
    """
    out = aligned[aligned["window"].eq("outcome") & aligned["player_id"].isin(ids)]
    out = out.sort_values(["player_id", "t_rel_minutes"], kind="stable")
    gap_next = out.groupby("player_id", sort=False)["t_rel_minutes"].shift(-1) - out["t_rel_minutes"]
    return out.assign(
        date=out["active_day"],
        pwin=out["success_probability"] * 100,
        log10_bet=np.log10(out["bet_size"]),
        payout_value=out["payout_size"] - out["bet_size"],
        session_break=gap_next > session_gap_minutes,
    )


def play_features(out: pd.DataFrame) -> pd.DataFrame:
    """Length of play and value of bets over the outcome window, one row per player.

    * ``bets_per_day_log10``: log10 of bets per active day.
    * ``session_median_min_log10``: log10(1 + the median session length in
      minutes). A session runs from its first bet to its last, so a one-bet
      session lasts 0 minutes (hence the 1 +). Sessions are those of
      ``outcome_bets``.
    * ``bet_gbp_mean_log10``, ``bet_gbp_sd_log10``: mean and SD (population) of
      log10 stake in GBP, at each bet's daily ETH/GBP rate, like the rules'
      money thresholds.
    """
    player = out["player_id"]
    starts = out["session_break"].groupby(player, sort=False).shift(fill_value=False)
    session = starts.astype("int64").groupby(player, sort=False).cumsum().rename("session")
    t = out.groupby([player, session], sort=False)["t_rel_minutes"]
    minutes = (t.max() - t.min()).groupby(level=0, sort=False).median()
    g = out.groupby(player, sort=False)
    stake = np.log10(out["bet_size_gbp"]).groupby(player, sort=False)
    return pd.DataFrame(
        {
            "bets_per_day_log10": np.log10(g.size() / g["active_day"].nunique()),
            "session_median_min_log10": np.log10(1 + minutes),
            "bet_gbp_mean_log10": stake.mean(),
            "bet_gbp_sd_log10": stake.std(ddof=0),
        }
    )


def features(aligned: pd.DataFrame, ids: pd.Index, session_gap_minutes: float) -> pd.DataFrame:
    """#14's 8 clustering features and the 4 play features over the outcome
    window, one row per player.

    Players with no outcome bets are absent.
    """
    out = outcome_bets(aligned, ids, session_gap_minutes)
    f = sandor_bako.cluster_features(out).join(play_features(out))
    return f[ALL_FEATURES].sort_index().rename_axis("player_id")


def vif(x: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each column: 1 / (1 - R²) of that column
    regressed on the others, i.e. the diagonal of the inverse correlation matrix."""
    return pd.Series(np.diag(np.linalg.inv(x.corr().to_numpy())), index=x.columns)


def collinearity(x: pd.DataFrame) -> dict:
    """The most correlated pair (Pearson) and every column's VIF."""
    r = x.corr().where(~np.eye(x.shape[1], dtype=bool)).abs().stack()
    pair = r.idxmax()
    return {
        "max_abs_r": round(float(r.max()), 4),
        "max_abs_r_pair": list(pair),
        "vif": {k: round(float(v), 4) for k, v in vif(x).items()},
    }


def standardise(x: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """z-scores (population SD), fitted on ``x``."""
    scaler = StandardScaler().fit(x)
    return pd.DataFrame(scaler.transform(x), index=x.index, columns=x.columns), scaler


# --- Round 1: #14's trimmed k-means ----------------------------------------


def _trim_assign(z: np.ndarray, centres: np.ndarray, n_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centre for the ``n_in`` points closest to any centre; -1 for the
    rest. Also returns every point's squared distance to its nearest centre."""
    d2 = ((z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    nearest = d2.argmin(axis=1)
    dmin = d2[np.arange(len(z)), nearest]
    keep = np.zeros(len(z), dtype=bool)
    keep[np.argsort(dmin, kind="stable")[:n_in]] = True
    return np.where(keep, nearest, -1), dmin


def trimmed_kmeans(
    z: np.ndarray, k: int, trim: float, runs: int, seed: int, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray, float]:
    """Trimmed k-means (Cuesta-Albertos et al., 1997), as ``trimcluster::trimkmeans``.

    Each run starts from ``k`` distinct random points as centres and repeats
    concentration steps: keep the ceil((1 - trim) n) points closest to their
    nearest centre, assign them to it, and move each centre to the mean of its
    points, until the assignment stops changing. The run with the smallest
    trimmed criterion (mean squared distance of the kept points to their
    centre) wins.

    Returns the labels (0..k-1; -1 = trimmed), the centres and the criterion.
    """
    rng = np.random.default_rng(seed)
    n = len(z)
    n_in = int(np.ceil((1 - trim) * n))
    best = (np.inf, None, None)
    for _ in range(runs):
        centres = z[rng.choice(n, size=k, replace=False)].astype(float)
        labels, _ = _trim_assign(z, centres, n_in)
        for _ in range(max_iter):
            for c in range(k):
                if (labels == c).any():
                    centres[c] = z[labels == c].mean(axis=0)
            new, _ = _trim_assign(z, centres, n_in)
            if np.array_equal(new, labels):
                break
            labels = new
        labels, dmin = _trim_assign(z, centres, n_in)
        criterion = float(dmin[labels >= 0].sum() / n_in)
        if criterion < best[0]:
            best = (criterion, labels, centres.copy())
    return best[1], best[2], best[0]


def silhouette_dunn(z: np.ndarray, labels: np.ndarray) -> dict:
    """Average silhouette width and Dunn index of the non-trimmed points, as
    ``fpc::cluster.stats`` in #14's code. Dunn = the smallest distance between
    two clusters / the largest distance inside one."""
    kept = labels >= 0
    zk, lk = z[kept], labels[kept]
    d = pairwise_distances(zk)
    same = lk[:, None] == lk[None, :]
    return {
        "silhouette": round(float(silhouette_score(d, lk, metric="precomputed")), 4),
        "dunn": round(float(d[~same].min() / d[same].max()), 4),
    }


def run_kmeans(x: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Standardise and fit #14's trimmed k-means with k = 2, all on ``x``.

    ``cluster`` is 1 for the intensive cluster (the higher median ``ngames``),
    0 for the casual one and -1 for the trimmed players.
    """
    z, scaler = standardise(x)
    labels, centres, criterion = trimmed_kmeans(z.to_numpy(), 2, cfg["trim"], cfg["runs"], cfg["seed"], cfg["max_iter"])
    ngames = x["ngames"].to_numpy()
    intensive = int(np.argmax([np.median(ngames[labels == c]) for c in (0, 1)]))
    cluster = np.select([labels == intensive, labels >= 0], [1, 0], default=-1)
    kind = np.array(KINDS["kmeans"])[np.where(cluster < 0, 2, cluster)]
    out = z.add_prefix("z_").assign(cluster=cluster, kind=kind)
    params = {
        "k": 2,
        "trim": cfg["trim"],
        "runs": cfg["runs"],
        "seed": cfg["seed"],
        "criterion": round(criterion, 6),
        "centres_z": {
            name: dict(zip(x.columns, np.round(centres[c], 4).tolist()))
            for name, c in (("casual", 1 - intensive), ("intensive", intensive))
        },
        "scaler": scaler,
    } | silhouette_dunn(z.to_numpy(), labels)
    return out, params


def k_sweep(x: pd.DataFrame, cfg: dict) -> list[dict]:
    """Silhouette and Dunn for every k in ``k_range``: #14's paper says these
    chose k = 2, while its code fixes k = 2."""
    z = standardise(x)[0].to_numpy()
    rows = []
    for k in cfg["k_range"]:
        labels, _, criterion = trimmed_kmeans(z, k, cfg["trim"], cfg["runs"], cfg["seed"], cfg["max_iter"])
        sizes = np.bincount(labels[labels >= 0], minlength=k)
        rows.append(
            {"k": k, "criterion": round(criterion, 4), "smallest_cluster_share": round(float(sizes.min() / len(z)), 4)}
            | silhouette_dunn(z, labels)
        )
    return rows


# --- Rounds 2 and 3: DBSCAN --------------------------------------------------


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


def describe_dbscan(kind: pd.Series, cluster: pd.Series) -> dict:
    sizes = cluster[cluster >= 0].value_counts().sort_index()
    return {
        "n_clusters": int(len(sizes)),
        "cluster_sizes": {int(k): int(v) for k, v in sizes.items()},
        "largest_cluster_share": round(float(sizes.max() / len(kind)), 4) if len(sizes) else 0.0,
        "kinds": {k: int(kind.eq(k).sum()) for k in KINDS["dbscan"]},
        "noise_share": round(float(kind.eq("noise").mean()), 4),
    }


def sensitivity(x: pd.DataFrame, cfg: dict, flagged: pd.Series) -> list[dict]:
    """Cluster count and noise for every ``min_samples`` x eps factor in the
    config grid, with ``min_samples`` = each multiple x the number of features
    and eps = factor x that ``min_samples``'s knee. ``flagged`` is one rule
    label, shown against noise for reading only."""
    rows = []
    for per_feature in cfg["sensitivity"]["min_samples_per_feature"]:
        ms = per_feature * x.shape[1]
        for factor in cfg["sensitivity"]["eps_factors"]:
            out, params = run_dbscan(x, cfg, min_samples=ms, eps_factor=factor)
            noise = out["kind"].eq("noise")
            rows.append(
                {"min_samples": ms, "eps_factor": factor, "eps": round(params["eps"], 4)}
                | describe_dbscan(out["kind"], out["cluster"])
                | {
                    "flagged_share_of_noise": round(float(flagged[noise].mean()), 4) if noise.any() else None,
                    "noise_share_of_flagged": round(float(noise[flagged].mean()), 4),
                }
            )
    return rows


# --- Every round ---------------------------------------------------------------


def run(method: str, x: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, dict]:
    """One round: ``method`` (``kmeans`` or ``dbscan``) on ``x``, with its
    block of ``config/model_params.yaml``."""
    if method == "kmeans":
        return run_kmeans(x, params["kmeans"])
    if method == "dbscan":
        return run_dbscan(x, params["dbscan"])
    raise ValueError(f"unknown clustering method: {method}")


def overlay(kind: pd.Series, lab: pd.DataFrame, kinds: list[str]) -> dict:
    """For every rule label and every kind: players, flagged players, the
    flagged share, and the kind's share of all flagged players."""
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
            for k in kinds
        } | {"flagged_total": int(flagged.sum())}
    return out


def jaccard(a: pd.Series, b: pd.Series) -> float:
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 1.0


def fold_stability(method: str, x: pd.DataFrame, folds: pd.Series, params: dict, kind: pd.Series) -> list[dict]:
    """Refit the round (scaler included) without each CV fold, and compare its
    highlighted players (intensive or noise) with the full fit on the players
    both fits saw."""
    highlight = HIGHLIGHT[method]
    rows = []
    for f in sorted(folds.unique()):
        keep = folds.index[folds.ne(f)]
        out, p = run(method, x.loc[keep], params)
        b = out["kind"].eq(highlight)
        rows.append(
            {
                "fold_left_out": int(f),
                "players": int(len(keep)),
                **({"eps": round(p["eps"], 4)} if "eps" in p else {}),
                f"{highlight}_share": round(float(b.mean()), 4),
                f"{highlight}_jaccard_vs_full_fit": round(jaccard(kind.loc[keep].eq(highlight), b), 4),
            }
        )
    return rows


def compare(kind_a: pd.Series, kind_b: pd.Series, method_a: str, method_b: str) -> dict:
    """How two rounds line up: a kind x kind count table and the Jaccard overlap
    of their highlighted players."""
    table = pd.crosstab(kind_a, kind_b).reindex(index=KINDS[method_a], columns=KINDS[method_b], fill_value=0)
    return {
        "kinds": {a: {b: int(table.loc[a, b]) for b in table.columns} for a in table.index},
        "highlight_jaccard": round(jaccard(kind_a.eq(HIGHLIGHT[method_a]), kind_b.eq(HIGHLIGHT[method_b])), 4),
    }


def summarise_fit(method: str, out: pd.DataFrame, p: dict, n_cohort: int) -> dict:
    kind, cluster = out["kind"], out["cluster"]
    if method == "dbscan":
        fitted = {k: round(v, 4) if isinstance(v, float) else v for k, v in p.items() if k != "scaler"}
        return fitted | describe_dbscan(kind, cluster)
    fitted = {k: v for k, v in p.items() if k != "scaler"}
    return fitted | {
        "kinds": {k: int(kind.eq(k).sum()) for k in KINDS["kmeans"]},
        "intensive_share_of_stayers": round(float(kind.eq("intensive").mean()), 4),
        # #14's Table 3 prevalence: the intensive label over the whole cohort.
        "intensive_share_of_cohort": round(float(kind.eq("intensive").sum() / n_cohort), 4),
    }


def build(aligned: pd.DataFrame, players: pd.DataFrame, params: dict, session_gap_minutes: float):
    """The player table (features, z-scores and, per round, cluster, kind and
    the DBSCAN k-distance) and the summary. ``params`` is the whole
    ``config/model_params.yaml``."""
    cfg = params["clustering"]
    ids = training_stayers(players)
    x = features(aligned, ids, session_gap_minutes)
    if len(x) != len(ids):
        raise ValueError(f"{len(ids) - len(x)} training stayers have no outcome bets")
    unknown = {f for cols in cfg["feature_sets"].values() for f in cols} - set(ALL_FEATURES)
    if unknown:
        raise ValueError(f"feature sets name columns that are not clustering features: {sorted(unknown)}")

    z, scaler = standardise(x)
    table = x.join(z.add_prefix("z_"))
    lab = split.labels(players.loc[x.index]).drop(columns="stayed")
    folds = players.loc[x.index, "fold"]
    train = players[players["cohort"] & players["set"].eq("train")]

    rounds = {}
    for name, r in cfg["rounds"].items():
        method, cols = r["method"], cfg["feature_sets"][r["features"]]
        out, p = run(method, x[cols], params)
        table[f"cluster_{name}"] = out["cluster"]
        table[f"kind_{name}"] = out["kind"]
        if method == "dbscan":
            table[f"k_distance_{name}"] = out["k_distance"]
        rounds[name] = {
            "method": method,
            "feature_set": r["features"],
            "features": list(cols),
            "highlight": HIGHLIGHT[method],
            "collinearity": collinearity(x[cols]),
            "fit": summarise_fit(method, out, p, len(train)),
            "rule_overlay": overlay(out["kind"], lab, KINDS[method]),
            "fold_stability": fold_stability(method, x[cols], folds, params, out["kind"]),
        }
        if method == "kmeans":
            rounds[name]["k_sweep"] = k_sweep(x[cols], params["kmeans"])
        else:
            rounds[name]["sensitivity"] = sensitivity(x[cols], params["dbscan"], lab["any rule"].astype(bool))

    summary = {
        "players": {
            "train_cohort": int(len(train)),
            "train_stayed": int(len(ids)),
            "train_not_stayed_not_clustered": int(len(train) - len(ids)),
        },
        "features": ALL_FEATURES,
        "session_gap_minutes": session_gap_minutes,
        "scaler": {
            "mean": dict(zip(ALL_FEATURES, np.round(scaler.mean_, 6).tolist())),
            "sd": dict(zip(ALL_FEATURES, np.round(scaler.scale_, 6).tolist())),
        },
        "rounds": rounds,
        "comparison": {
            f"{a} vs {b}": compare(table[f"kind_{a}"], table[f"kind_{b}"], rounds[a]["method"], rounds[b]["method"])
            for a, b in itertools.combinations(cfg["rounds"], 2)
        },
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

    print(f"training stayers clustered: {len(table):,}")
    for i, (name, s) in enumerate(summary["rounds"].items(), 1):
        f, h = s["fit"], s["highlight"]
        rule = s["rule_overlay"]["any rule"][h]
        setting = (f"k {f['k']}, trim {f['trim']}, silhouette {f['silhouette']}, Dunn {f['dunn']}"
                   if s["method"] == "kmeans" else f"min_samples {f['min_samples']}, eps {f['eps']:.3f}")
        print(f"round {i} [{name}] {len(s['features'])} features | {setting}")
        print(f"  kinds {f['kinds']} | any rule flags {rule['rate']:.1%} of {h}, "
              f"which holds {rule['share_of_flagged']:.1%} of the flagged")
    for name, c in summary["comparison"].items():
        print(f"{name}: highlighted players Jaccard {c['highlight_jaccard']:.2f}")
    for path in (CLUSTERS, SUMMARY):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
