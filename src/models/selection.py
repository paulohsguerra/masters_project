"""Does feature selection help the SVM? A nested check (Objective 4).

For each CV fold of the training players (``src/models/svm.py``), selection
runs on the other four folds only, with its own inner stratified CV, and the
selected model is scored once on the held-out fold against the rule label, as
PRAUC among players who reached day 3 and among stayers. Choosing a set on all
the training players and then scoring the same folds would let the selection
see the validation players, and flatter it.

Compared, all on the SVM's players, features and rule label:

* **all features**: the SVM as it is, at its chosen C (``svm``'s CV);
* **forward stepwise**: start empty, add the feature that most raises the
  inner-CV PRAUC, until all are in; keep the best subset on the path (on a
  tie, the smaller);
* **backward stepwise**: start full, remove the feature whose removal leaves
  the highest inner-CV PRAUC, down to one; keep the best subset on the path;
* **L1-penalised SVM**: the penalty sets some weights to exactly 0; its C is
  chosen on the inner CV from ``l1_C_grid``.

The stepwise searches use the SVM's chosen C. That C was chosen on the outer
folds with all features, which favours "all features" only as much as C
matters (little: ``notebooks/05_svm.ipynb``, section 3).

Writes:
    reports/05_feature_selection_summary.json   outer PRAUC per fold, method and
                                                view; the subsets kept; the
                                                forward and backward paths

Usage:
    python -m src.models.selection            (after python -m src.models.svm)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.evaluation import split
from src.features.common import PROJECT_ROOT, load_config
from src.models import svm

SUMMARY = PROJECT_ROOT / "reports" / "05_feature_selection_summary.json"
METHODS = ["all features", "forward stepwise", "backward stepwise", "L1-penalised"]


def model(C: float, cfg: dict, penalty: str = "l2") -> Pipeline:
    """Scaler and linear SVM in one pipeline, so each inner fold scales on its
    own players. With the L2 penalty it is ``svm.fit``'s model."""
    return make_pipeline(
        StandardScaler(),
        LinearSVC(C=C, penalty=penalty, class_weight=cfg["class_weight"], dual="auto" if penalty == "l2" else False,
                  max_iter=cfg["max_iter"], random_state=0),
    )


def inner_prauc(X: pd.DataFrame, y: pd.Series, cols: list[str], C: float, cfg: dict, n_folds: int, seed: int,
                penalty: str = "l2") -> float:
    """Mean PRAUC over an inner stratified CV of ``X`` (training folds only)."""
    cv = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    return float(cross_val_score(model(C, cfg, penalty), X[cols], y, cv=cv, scoring="average_precision").mean())


def stepwise(X: pd.DataFrame, y: pd.Series, features: list[str], direction: str, score) -> list[tuple[list[str], float]]:
    """Greedy forward or backward selection on ``score(cols)``: every subset on
    the path with its score. Forward ends with every feature in; backward
    starts with every feature in and ends with one."""
    if direction not in ("forward", "backward"):
        raise ValueError(f"unknown direction: {direction}")
    if direction == "forward":
        chosen, path = [], []
        while len(chosen) < len(features):
            trials = {f: score(chosen + [f]) for f in features if f not in chosen}
            best = max(trials, key=trials.get)
            chosen = chosen + [best]
            path.append((list(chosen), trials[best]))
    else:
        chosen = list(features)
        path = [(list(chosen), score(chosen))]
        while len(chosen) > 1:
            trials = {f: score([c for c in chosen if c != f]) for f in chosen}
            best = max(trials, key=trials.get)
            chosen = [c for c in chosen if c != best]
            path.append((list(chosen), trials[best]))
    return path


def best_on_path(path: list[tuple[list[str], float]]) -> list[str]:
    """The highest-scoring subset; on a tie, the smaller one."""
    return min(path, key=lambda p: (-round(p[1], 10), len(p[0])))[0]


def l1_select(X: pd.DataFrame, y: pd.Series, features: list[str], cfg: dict, scfg: dict, seed: int):
    """L1 SVM with its C chosen on the inner CV; returns C, the kept features
    and the fitted model."""
    scores = {C: inner_prauc(X, y, features, C, cfg, scfg["inner_folds"], seed, "l1") for C in scfg["l1_C_grid"]}
    C = max(scores, key=scores.get)
    m = model(C, cfg, "l1").fit(X[features], y)
    kept = [f for f, w in zip(features, m[-1].coef_[0]) if abs(w) > 1e-10]
    return C, kept, m


def nested(X: pd.DataFrame, y: pd.Series, players: pd.DataFrame, C: float, cfg: dict, scfg: dict):
    """Outer PRAUC of every method on every fold and view, the subsets each
    kept, and each fold's forward and backward paths."""
    features, v = list(X.columns), svm.views(players)
    rows, kept, paths = [], {m: [] for m in METHODS}, {"forward": {}, "backward": {}}
    for f in sorted(players["fold"].unique()):
        tr, va = players["fold"].ne(f).to_numpy(), players["fold"].eq(f).to_numpy()
        Xtr, ytr, Xva, yva = X[tr], y[tr].astype(int), X[va], y[va]
        seed = scfg["seed"] + int(f)

        def score(cols):
            return inner_prauc(Xtr, ytr, cols, C, cfg, scfg["inner_folds"], seed)

        fits = {"all features": (features, model(C, cfg).fit(Xtr, ytr))}
        for direction in ("forward", "backward"):
            path = stepwise(Xtr, ytr, features, direction, score)
            paths[direction][int(f)] = [{"features": p[0], "inner_prauc": round(p[1], 4)} for p in path]
            cols = best_on_path(path)
            fits[f"{direction} stepwise"] = (cols, model(C, cfg).fit(Xtr[cols], ytr))
        C_l1, cols, m = l1_select(Xtr, ytr, features, cfg, scfg, seed)
        fits["L1-penalised"] = (features, m)  # zero weights already drop the rest

        row = {"fold": int(f), "L1 C": C_l1}
        for method in METHODS:
            cols, m = fits[method]
            d = m.decision_function(Xva[cols])
            kept_cols = cols if method != "L1-penalised" else [c for c, w in zip(features, m[-1].coef_[0]) if abs(w) > 1e-10]
            kept[method].append(kept_cols)
            row[f"{method} n"] = len(kept_cols)
            for w in svm.VIEWS:
                row[f"{method} {w}"] = svm.prauc(yva, d, v.loc[va, w])
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold"), kept, paths


def build(params: dict, C: float | None = None) -> dict:
    """The nested check on the SVM's training players. ``C``: the SVM's chosen
    C (default: read from ``reports/05_svm_summary.json``)."""
    cfg, scfg = params["svm"], params["feature_selection"]
    if C is None:
        C = float(json.loads(svm.SUMMARY.read_text())["chosen"]["C"])
    cohort, X_all, y = svm.load()
    train = svm.prediction_point(cohort, "train")
    X, ytr = X_all.loc[train.index], y.loc[train.index].astype(bool)
    if X.isna().any().any():
        raise ValueError("training players with missing features")
    table, kept, paths = nested(X, ytr, train, C, cfg, scfg)
    base = table["all features reached_day3"]
    features = list(X.columns)
    return {
        "C": C,
        "players": int(len(X)),
        "positives": int(ytr.sum()),
        "inner_folds": scfg["inner_folds"],
        "per_fold": table.round(4).reset_index().to_dict(orient="records"),
        "mean_prauc": {m: {w: round(float(table[f"{m} {w}"].mean()), 4) for w in svm.VIEWS} for m in METHODS},
        "sd_prauc": {m: {w: round(float(table[f"{m} {w}"].std()), 4) for w in svm.VIEWS} for m in METHODS},
        "folds_above_all_features": {m: int((table[f"{m} reached_day3"] > base + 1e-12).sum()) for m in METHODS[1:]},
        "mean_features_kept": {m: round(float(table[f"{m} n"].mean()), 1) for m in METHODS},
        "folds_keeping_each_feature": {m: {f: int(sum(f in cols for cols in kept[m])) for f in features}
                                       for m in METHODS},
        "kept": kept,
        "paths": paths,
    }


def write(summary: dict) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    summary = build(load_config(split.MODEL_PARAMS))
    write(summary)
    print(f"C {summary['C']:g} | {summary['players']:,} training players, {summary['positives']} positives")
    for m in METHODS:
        p = summary["mean_prauc"][m]
        print(f"  {m:18s} outer PRAUC reached day 3 {p['reached_day3']:.3f}, stayers {p['stayers']:.3f} | "
              f"features kept {summary['mean_features_kept'][m]}")
    print(f"wrote {SUMMARY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
