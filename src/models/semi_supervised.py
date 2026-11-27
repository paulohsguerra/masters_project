"""The proposal's semi-supervised step, as a check: does an SVM trained on
confident labels, where the rule and DBSCAN agree, rank players better than the
SVM trained on the rule as it is? (Objectives 2 and 4)

The SVM it trains is scored exactly as ``src/models/svm.py`` scores the
rule-supervised one: the same players (training players who reached active
day 3), features, CV folds, C grid and target (the rule on every validation
player). Only the training labels differ.

1. **Confident labels** (training folds only). DBSCAN
   (``src/labelling/cluster.py``) is refitted, scaler and eps included, on the
   stayers of the training folds, on their outcome-window features
   (``data/processed/clusters.parquet``), so no validation player shapes a
   training label. Then:

   * **positive:** flagged by the rule *and* DBSCAN noise;
   * **negative:** not flagged and inside the cluster (core or border), or did
     not stay (no outcome bets, so never flagged; #14);
   * **unlabelled:** where the two disagree: flagged inside the cluster, or
     unflagged noise.
2. **The unlabelled** (``unlabelled_grid``): ``drop`` leaves them out;
   ``self_train`` fits on the confident labels, gives each unlabelled player
   outside the margin the SVM's label, refits, and repeats until it adds none
   (or ``max_iter`` rounds).
3. **DBSCAN settings.** The ``dbscan`` block's own setting (the headline) and
   every ``min_samples`` x eps factor of its sensitivity grid.
4. **CV.** For every setting x handling x C, fit on four folds and score the
   fifth as PRAUC in each view; per setting, the best handling and C by mean
   PRAUC among players who reached day 3, against the rule-supervised SVM's
   chosen C on the same folds.

It fits nothing that the SVM or the test evaluation uses.

Writes:
    reports/05_semi_supervised_summary.json   labels per setting, the CV grid,
                                              the best per setting, the
                                              rule-supervised reference

Usage:
    python -m src.models.semi_supervised      (after python -m src.labelling.cluster)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.evaluation import split
from src.features.common import PROJECT_ROOT, load_config
from src.labelling import cluster, markers
from src.models import svm

SUMMARY = PROJECT_ROOT / "reports" / "05_semi_supervised_summary.json"
SETTING = ["min_samples", "eps_factor", "default"]


def settings(dcfg: dict) -> list[dict]:
    """The DBSCAN settings tried: the sensitivity grid, with the ``dbscan``
    block's own setting marked ``default`` (and added if the grid lacks it)."""
    n = len(dcfg["features"])
    own = (dcfg["min_samples_per_feature"] * n, 1.0)
    grid = [(m * n, float(f)) for m in dcfg["sensitivity"]["min_samples_per_feature"]
            for f in dcfg["sensitivity"]["eps_factors"]]
    if own not in grid:
        grid.insert(0, own)
    return [{"min_samples": m, "eps_factor": f, "default": (m, f) == own} for m, f in grid]


def noise(x: pd.DataFrame, dcfg: dict, min_samples: int, eps_factor: float) -> pd.Series:
    """DBSCAN noise (bool) among the players of ``x``, refitted on them."""
    out, _ = cluster.run_dbscan(x, dcfg, min_samples=min_samples, eps_factor=eps_factor)
    return out["kind"].eq("noise")


def confident_labels(y: pd.Series, stayed: pd.Series, is_noise: pd.Series) -> pd.Series:
    """1 (flagged and noise), 0 (unflagged inside the cluster, or did not stay)
    or NaN (unlabelled) for the players of ``y``. ``is_noise`` must cover every
    stayer."""
    y, stayed = y.astype(bool), stayed.astype(bool)
    missing = y.index[stayed].difference(is_noise.index)
    if len(missing):
        raise ValueError(f"{len(missing)} stayers have no DBSCAN result")
    nz = is_noise.reindex(y.index, fill_value=False).astype(bool)
    lab = pd.Series(np.nan, index=y.index)
    lab[~stayed] = 0.0
    lab[stayed & y & nz] = 1.0
    lab[stayed & ~y & ~nz] = 0.0
    return lab


def counts(lab: pd.Series, y: pd.Series) -> dict:
    """How many players each training label holds, and why the unlabelled are."""
    unl = lab.isna()
    return {
        "positives": int(lab.eq(1).sum()),
        "negatives": int(lab.eq(0).sum()),
        "unlabelled": int(unl.sum()),
        "unlabelled_flagged_in_cluster": int((unl & y).sum()),
        "unlabelled_unflagged_noise": int((unl & ~y).sum()),
    }


def _svm(C: float, cfg: dict) -> LinearSVC:
    return LinearSVC(C=C, class_weight=cfg["class_weight"], dual="auto", max_iter=cfg["max_iter"], random_state=0)


def fit(X: pd.DataFrame, lab: pd.Series, C: float, handling: str, cfg: dict, st: dict):
    """Scaler (on every player of ``X``) and SVM on the labelled players, with
    self-training or not. Returns the scaler, the SVM and what self-training added."""
    if handling not in ("self_train", "drop"):
        raise ValueError(f"unknown handling of the unlabelled: {handling}")
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    known = lab.notna().to_numpy()
    Zl, yl = Z[known], lab.to_numpy()[known].astype(int)
    Zu = Z[~known] if handling == "self_train" else Z[:0]
    model = _svm(C, cfg).fit(Zl, yl)
    added = {"rounds": 0, "positives": 0, "negatives": 0}
    for _ in range(st["max_iter"]):
        if not len(Zu):
            break
        d = model.decision_function(Zu)
        sure = np.abs(d) >= st["margin"]
        if not sure.any():
            break
        Zl, yl = np.vstack([Zl, Zu[sure]]), np.concatenate([yl, (d[sure] > 0).astype(int)])
        added["rounds"] += 1
        added["positives"] += int((d[sure] > 0).sum())
        added["negatives"] += int((d[sure] <= 0).sum())
        Zu = Zu[~sure]
        model = _svm(C, cfg).fit(Zl, yl)
    return scaler, model, added


def cross_validate(X: pd.DataFrame, y: pd.Series, players: pd.DataFrame, cx: pd.DataFrame, params: dict) -> pd.DataFrame:
    """PRAUC of every DBSCAN setting x handling x C on every validation fold
    and view, with DBSCAN refitted on each training fold's stayers. ``cx``:
    DBSCAN's features of the stayers among ``players``."""
    cfg, dcfg, scfg = params["svm"], params["dbscan"], params["semi_supervised"]
    v, stayed = svm.views(players), players["stayed"].astype(bool)
    rows = []
    for f in sorted(players["fold"].unique()):
        tr, va = players.index[players["fold"].ne(f)], players.index[players["fold"].eq(f)]
        stayers = tr[stayed[tr].to_numpy()]
        for s in settings(dcfg):
            lab = confident_labels(y[tr], stayed[tr], noise(cx.loc[stayers], dcfg, s["min_samples"], s["eps_factor"]))
            n = counts(lab, y[tr].astype(bool))
            for unl in scfg["unlabelled_grid"]:
                for C in cfg["C_grid"]:
                    scaler, model, added = fit(X.loc[tr], lab, C, unl, cfg, scfg["self_training"])
                    d = svm.decision(scaler, model, X.loc[va])
                    rows.append(s | {"handling": unl, "C": C, "fold": int(f)} | n
                                | {"self_added_positives": added["positives"], "self_added_negatives": added["negatives"]}
                                | {f"prauc_{w}": svm.prauc(y[va], d, v.loc[va, w]) for w in svm.VIEWS})
    return pd.DataFrame(rows)


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD of PRAUC over the folds, and the mean label counts, per
    setting x handling x C."""
    keys = SETTING + ["handling", "C"]
    agg = cv.groupby(keys)[[f"prauc_{w}" for w in svm.VIEWS]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    extra = cv.groupby(keys)[["positives", "negatives", "unlabelled", "self_added_positives",
                              "self_added_negatives"]].mean()
    return agg.join(extra).reset_index()


def best_per_setting(table: pd.DataFrame) -> pd.DataFrame:
    """The handling and C with the best mean PRAUC among players who reached
    day 3, for each DBSCAN setting."""
    t = table.sort_values("prauc_reached_day3_mean", ascending=False, kind="stable")
    return t.groupby(SETTING, sort=False).head(1).sort_values(["min_samples", "eps_factor"]).reset_index(drop=True)


def rule_supervised(X: pd.DataFrame, y: pd.Series, players: pd.DataFrame, cfg: dict) -> tuple[dict, pd.Series]:
    """The rule-supervised SVM on the same folds (``svm.cross_validate``): its
    chosen C, mean and SD PRAUC per view, and its PRAUC per fold."""
    cv, _, _ = svm.cross_validate(X, y, players, cfg)
    best = svm.summarise_cv(cv).sort_values("prauc_reached_day3_mean", ascending=False).iloc[0]
    C = float(best["C"])
    out = {"C": C} | {f"prauc_{w}": round(float(best[f"prauc_{w}_mean"]), 4) for w in svm.VIEWS} \
        | {f"prauc_{w}_sd": round(float(best[f"prauc_{w}_std"]), 4) for w in svm.VIEWS}
    return out, cv[cv["C"].eq(C)].set_index("fold")["prauc_reached_day3"]


def load(params: dict):
    """The SVM's training players, features and rule label, and DBSCAN's
    features of the training stayers."""
    cohort, X_all, y = svm.load()
    train = svm.prediction_point(cohort, "train")
    cx = pd.read_parquet(cluster.CLUSTERS).set_index("player_id")[params["dbscan"]["features"]]
    stayers = train.index[train["stayed"].astype(bool)]
    if not cx.index.sort_values().equals(stayers.sort_values()):
        raise ValueError(f"{cluster.CLUSTERS.name} is not this split's training stayers: "
                         "run python -m src.labelling.cluster first")
    return train, X_all.loc[train.index], y.loc[train.index].astype(bool), cx


def build(params: dict) -> tuple[pd.DataFrame, dict]:
    """The CV rows (one per setting x handling x C x fold) and the summary."""
    dcfg = params["dbscan"]
    train, X, y, cx = load(params)
    stayed = train["stayed"].astype(bool)
    if X.isna().any().any():
        raise ValueError("training players with missing features")

    labels = []
    for s in settings(dcfg):
        nz = noise(cx, dcfg, s["min_samples"], s["eps_factor"])
        labels.append(s | {"noise": int(nz.sum())} | counts(confident_labels(y, stayed, nz), y))

    cv = cross_validate(X, y, train, cx, params)
    table = summarise_cv(cv)
    best = best_per_setting(table)
    ref, ref_folds = rule_supervised(X, y, train, params["svm"])
    head = best[best["default"]].iloc[0]
    head_folds = cv[cv["default"] & cv["handling"].eq(head["handling"]) & cv["C"].eq(head["C"])] \
        .set_index("fold")["prauc_reached_day3"]

    def r4(df: pd.DataFrame) -> list[dict]:
        return df.round({c: 4 for c in df.columns if c.startswith("prauc_")}).to_dict(orient="records")

    summary = {
        "rule": markers.RULE,
        "training": {"players": int(len(train)), "positives": int(y.sum()),
                     "stayers": int(stayed.sum()), "not_stayed": int((~stayed).sum())},
        "labels_on_all_training_players": labels,
        "rule_supervised": ref,
        "best_per_setting": r4(best),
        "headline": {k: (bool(v) if k == "default" else v) for k, v in r4(best[best["default"]])[0].items()},
        "per_fold_reached_day3": {
            "rule_supervised": ref_folds.round(4).to_dict(),
            "semi_supervised_headline": head_folds.round(4).to_dict(),
        },
        "cv": r4(table),
    }
    return cv, summary


def write(summary: dict) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    params = load_config(split.MODEL_PARAMS)
    _, summary = build(params)
    write(summary)

    t, ref, h = summary["training"], summary["rule_supervised"], summary["headline"]
    lab = next(r for r in summary["labels_on_all_training_players"] if r["default"])
    print(f"{t['players']:,} training players, {t['positives']} flagged | DBSCAN's own setting "
          f"(min_samples {lab['min_samples']}): {lab['noise']} noise, {lab['positives']} confident positives, "
          f"{lab['negatives']} negatives, {lab['unlabelled']} unlabelled")
    print(f"rule-supervised (C {ref['C']:g}): CV PRAUC reached day 3 {ref['prauc_reached_day3']:.3f}, "
          f"stayers {ref['prauc_stayers']:.3f}")
    print(f"semi-supervised, own setting ({h['handling']}, C {h['C']:g}): reached day 3 "
          f"{h['prauc_reached_day3_mean']:.3f}, stayers {h['prauc_stayers_mean']:.3f}")
    for r in summary["best_per_setting"]:
        print(f"  min_samples {r['min_samples']:>2}, eps x {r['eps_factor']:.2f}: {r['positives']:5.1f} positives "
              f"in fold | {r['handling']:<10} C {r['C']:<8g} | reached day 3 {r['prauc_reached_day3_mean']:.3f}, "
              f"stayers {r['prauc_stayers_mean']:.3f}")
    print(f"wrote {SUMMARY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
