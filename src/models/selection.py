"""Does feature selection help the main SVM? A nested check (Objective 3).

For each CV fold of the training players (``src/models/svm.py``), selection
runs on the other four folds only, with its own inner CV, and the selected
model is scored once on the held-out fold, against the rule label of every
player there, as PRAUC. Selecting on all the training players and then
scoring the same folds would let the selection see the validation players and
flatter it.

Compared, all under the main model's chosen setting (its C, and its training
labels without the unlabelled players):

* **all features**: the main model as it is;
* **forward stepwise**: start empty, add the feature that most raises the
  inner-CV PRAUC, until all are in; keep the best subset on the path;
* **backward stepwise**: start full, remove the feature whose removal leaves
  the highest inner-CV PRAUC; keep the best subset on the path;
* **L1-penalised SVM**: the penalty sets some weights to exactly 0; its C is
  chosen on the inner CV (``svm.selection.l1_C_grid``).

Writes:
    reports/08_feature_selection_summary.json   outer PRAUC per fold and method,
                                                subsets kept, forward paths

Usage:
    python -m src.models.selection
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.evaluation import split
from src.features.common import PROJECT_ROOT, load_config
from src.models import svm

SUMMARY = PROJECT_ROOT / "reports" / "08_feature_selection_summary.json"
METHODS = ["all features", "forward stepwise", "backward stepwise", "L1-penalised"]


def model(C: float, cfg: dict, penalty: str = "l2") -> Pipeline:
    """Scaler and linear SVM in one pipeline, so each inner fold scales on its own players."""
    return make_pipeline(StandardScaler(), LinearSVC(C=C, penalty=penalty, class_weight=cfg["class_weight"], dual=False,
                                                     max_iter=cfg["max_iter"]))


def inner_prauc(X: pd.DataFrame, y: pd.Series, cols: list[str], C: float, cfg: dict, seed: int,
                penalty: str = "l2") -> float:
    """Mean PRAUC over an inner stratified CV of ``X`` (training folds only)."""
    cv = StratifiedKFold(cfg["selection"]["inner_folds"], shuffle=True, random_state=seed)
    return float(cross_val_score(model(C, cfg, penalty), X[cols], y, cv=cv, scoring="average_precision").mean())


def stepwise(X: pd.DataFrame, y: pd.Series, features: list[str], direction: str, C: float, cfg: dict,
             seed: int) -> list[tuple[list[str], float]]:
    """Greedy forward or backward selection on inner-CV PRAUC: every subset on
    the path with its score."""
    chosen = [] if direction == "forward" else list(features)
    path = [] if direction == "forward" else [(list(chosen), inner_prauc(X, y, chosen, C, cfg, seed))]
    while (len(chosen) < len(features)) if direction == "forward" else (len(chosen) > 1):
        if direction == "forward":
            trials = {f: inner_prauc(X, y, chosen + [f], C, cfg, seed) for f in features if f not in chosen}
            best = max(trials, key=trials.get)
            chosen = chosen + [best]
        else:
            trials = {f: inner_prauc(X, y, [c for c in chosen if c != f], C, cfg, seed) for f in chosen}
            best = max(trials, key=trials.get)
            chosen = [c for c in chosen if c != best]
        path.append((list(chosen), trials[best]))
    return path


def best_on_path(path: list[tuple[list[str], float]]) -> list[str]:
    """The highest-scoring subset; on a tie, the smaller one."""
    return min(path, key=lambda p: (-round(p[1], 10), len(p[0])))[0]


def l1_select(X: pd.DataFrame, y: pd.Series, features: list[str], cfg: dict, seed: int):
    """L1 SVM with its C chosen on the inner CV; returns C, kept features, fitted model."""
    scores = {C: inner_prauc(X, y, features, C, cfg, seed, "l1") for C in cfg["selection"]["l1_C_grid"]}
    C = max(scores, key=scores.get)
    m = model(C, cfg, "l1").fit(X[features], y)
    kept = [f for f, w in zip(features, m[-1].coef_[0]) if abs(w) > 1e-10]
    return C, kept, m


def nested(X: pd.DataFrame, y: pd.Series, folds: pd.Series, features: list[str], C: float, cfg: dict):
    """Outer PRAUC of every method on every fold, the subsets each kept, and
    the forward path of each fold."""
    rows, kept, paths = [], {m: [] for m in METHODS}, {}
    for f in sorted(folds.unique()):
        tr, va = folds.ne(f).to_numpy(), folds.eq(f).to_numpy()
        Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
        seed = int(f)
        subsets = {"all features": list(features)}
        fwd = stepwise(Xtr, ytr, features, "forward", C, cfg, seed)
        subsets["forward stepwise"] = best_on_path(fwd)
        subsets["backward stepwise"] = best_on_path(stepwise(Xtr, ytr, features, "backward", C, cfg, seed))
        paths[int(f)] = [{"added": p[0][-1], "inner_prauc": round(p[1], 4)} for p in fwd]
        row = {"fold": int(f)}
        for method, cols in subsets.items():
            m = model(C, cfg).fit(Xtr[cols], ytr)
            row[method] = average_precision_score(yva, m.decision_function(Xva[cols]))
            row[f"{method} n"] = len(cols)
            kept[method].append(cols)
        C_l1, cols, m = l1_select(Xtr, ytr, features, cfg, seed)
        row["L1-penalised"] = average_precision_score(yva, m.decision_function(Xva))
        row["L1-penalised n"] = len(cols)
        row["L1 C"] = C_l1
        kept["L1-penalised"].append(cols)
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold"), kept, paths


def build(params: dict) -> dict:
    cfg = params["svm"]
    summary_svm = json.loads(svm.SUMMARY.read_text())
    main = cfg["main"]
    chosen = summary_svm["models"][main]["chosen"]
    cohort, X_all, y, score = svm.load(params)
    train = svm.population(cohort, cfg, "train")
    features = cfg["feature_sets"][main]
    lab = svm.training_labels(y.loc[train.index], train["stayed"].astype(bool), score, chosen["q"])
    known = lab.notna()
    X, yl, folds = X_all.loc[train.index, features][known], lab[known].astype(int), train["fold"][known]
    table, kept, paths = nested(X, yl, folds, features, chosen["C"], cfg)
    # Scored against the rule label of every validation player: with q = 1 the
    # training labels are the rule, so the two coincide.
    if chosen["q"] < 1:
        raise NotImplementedError("outer scoring against the rule label is only wired for q = 1")
    return {
        "model": main,
        "C": chosen["C"],
        "q": chosen["q"],
        "players": int(len(X)),
        "per_fold": table.round(4).reset_index().to_dict(orient="records"),
        "mean_prauc": {m: round(float(table[m].mean()), 4) for m in METHODS},
        "mean_features_kept": {m: round(float(table[f"{m} n"].mean()), 1) for m in METHODS},
        "folds_keeping_each_feature": {m: {f: int(sum(f in cols for cols in kept[m])) for f in features} for m in METHODS},
        "kept": kept,
        "forward_paths": paths,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    summary = build(load_config(split.MODEL_PARAMS))
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(f"{summary['model']} model, C {summary['C']}, {summary['players']:,} training players")
    for m in METHODS:
        print(f"  {m:18s} outer PRAUC {summary['mean_prauc'][m]:.3f} | features kept {summary['mean_features_kept'][m]}")
    print(f"wrote {SUMMARY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
