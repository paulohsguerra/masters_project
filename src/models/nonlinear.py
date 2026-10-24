"""Does a non-linear model beat the linear SVM? A nested check (Objective 3).

Interpretability is a hard requirement of the proposal, so the SVM is linear.
This check measures what that costs. For each CV fold of the training players
(``src/models/svm.py``), every model below has its settings chosen by an inner
CV on the other four folds only, and is then scored once on the held-out fold,
against the rule label, as PRAUC among players who reached day 3 and among
stayers. The linear SVM is tuned the same way, so the comparison is fair; its
C is not the one ``07`` chose on the outer folds.

Compared, on the main and the reference feature sets, with the rule as the
training label (q = 100%) and ``class_weight="balanced"``:

* **linear SVM**: the main model's form;
* **linear SVM + squares**: the square of each continuous feature added
  (curved effects, still one readable weight per term);
* **linear SVM + all degree-2 terms**: every square and product of two
  features added, each with its own weight (the explicit form of the
  degree-2 kernel);
* **RBF SVM** and **polynomial SVM (degree 2)**: kernels;
* **gradient boosting**: trees, which can find any interaction or threshold;
  a ceiling check, not a candidate.

Writes:
    reports/09_nonlinear_summary.json   outer PRAUC per fold, model and feature
                                        set, gains over linear, settings chosen

Usage:
    python -m src.models.nonlinear
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, LinearSVC

from src.evaluation import split
from src.features.common import PROJECT_ROOT, load_config
from src.models import svm

SUMMARY = PROJECT_ROOT / "reports" / "09_nonlinear_summary.json"
MODELS = ["linear SVM", "linear SVM + squares", "linear SVM + all degree-2 terms", "RBF SVM",
          "polynomial SVM (degree 2)", "gradient boosting"]
VIEWS = ["reached_day3", "stayers"]


def _linear(cfg: dict) -> LinearSVC:
    return LinearSVC(class_weight=cfg["class_weight"], dual="auto", max_iter=cfg["max_iter"], random_state=0)


def candidates(features: list[str], cfg: dict) -> dict:
    """Each model as (estimator, grid of settings for the inner CV). Scaling
    sits inside each pipeline, so every inner fold scales on its own players."""
    n = cfg["nonlinear"]
    continuous = [i for i, f in enumerate(features) if not f.endswith("_undefined")]
    squares = ColumnTransformer([("linear", "passthrough", list(range(len(features)))),
                                 ("square", FunctionTransformer(np.square), continuous)])
    C = {"linearsvc__C": cfg["C_grid"]}
    cw = cfg["class_weight"]
    return {
        "linear SVM": (make_pipeline(StandardScaler(), _linear(cfg)), C),
        "linear SVM + squares": (make_pipeline(StandardScaler(), squares, StandardScaler(), _linear(cfg)), C),
        "linear SVM + all degree-2 terms": (
            make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), _linear(cfg)), C),
        "RBF SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight=cw)),
                    {f"svc__{k}": v for k, v in n["rbf"].items()}),
        "polynomial SVM (degree 2)": (make_pipeline(StandardScaler(), SVC(kernel="poly", degree=2, coef0=1, class_weight=cw)),
                                      {f"svc__{k}": v for k, v in n["poly2"].items()}),
        "gradient boosting": (HistGradientBoostingClassifier(class_weight=cw, random_state=0), n["boosting"]),
    }


def nested(X: pd.DataFrame, y: pd.Series, folds: pd.Series, stayed: pd.Series, models: dict,
           inner_folds: int, n_jobs: int = -1) -> tuple[pd.DataFrame, dict]:
    """Outer PRAUC of every model on every fold (rows: fold × model), and the
    settings each fold's inner CV chose."""
    rows, chosen = [], {m: [] for m in models}
    for f in sorted(folds.unique()):
        tr, va = folds.ne(f).to_numpy(), folds.eq(f).to_numpy()
        st = stayed.to_numpy()[va]
        for name, (est, grid) in models.items():
            cv = StratifiedKFold(inner_folds, shuffle=True, random_state=int(f))
            gs = GridSearchCV(est, grid, scoring="average_precision", cv=cv, n_jobs=n_jobs).fit(X[tr], y[tr])
            d = gs.decision_function(X[va])
            rows.append({"fold": int(f), "model": name, "reached_day3": average_precision_score(y[va], d),
                         "stayers": average_precision_score(y[va][st], d[st])})
            chosen[name].append({k.split("__")[-1]: v for k, v in gs.best_params_.items()})
    return pd.DataFrame(rows), chosen


def summarise(table: pd.DataFrame, baseline: str = "linear SVM") -> pd.DataFrame:
    """Per model: mean and SD of the outer PRAUC in each view, the mean gain
    over ``baseline`` among players who reached day 3, and the folds where it
    is higher."""
    wide = table.pivot(index="fold", columns="model", values="reached_day3")
    gain = wide.sub(wide[baseline], axis=0)
    out = table.groupby("model", sort=False)[VIEWS].agg(["mean", "std"])
    out.columns = [f"{v}_{s}" for v, s in out.columns]
    out["gain_over_linear"] = gain.mean()
    out["folds_higher"] = (gain > 1e-9).sum()
    return out


def build(params: dict) -> dict:
    cfg = params["svm"]
    cohort, X_all, y, _ = svm.load(params)
    train = svm.population(cohort, cfg, "train")
    yl = y.loc[train.index].astype(int)
    summary = {"label": "the rule (q = 100%)", "players": int(len(train)), "base_rate": round(float(yl.mean()), 4),
               "feature_sets": {}}
    for role in ("main", "reference"):
        name = cfg[role]
        features = cfg["feature_sets"][name]
        table, chosen = nested(X_all.loc[train.index, features], yl, train["fold"], train["stayed"].astype(bool),
                               candidates(features, cfg), cfg["nonlinear"]["inner_folds"])
        s = summarise(table)
        summary["feature_sets"][name] = {
            "role": role,
            "features": len(features),
            "per_fold": table.round(4).to_dict(orient="records"),
            "summary": {m: {k: round(float(v), 4) for k, v in s.loc[m].items()} for m in s.index},
            "chosen": chosen,
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    summary = build(load_config(split.MODEL_PARAMS))
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(f"{summary['players']:,} training players who reached day 3, base rate {summary['base_rate']:.3f}")
    for name, fs in summary["feature_sets"].items():
        print(f"{name} features ({fs['role']}, {fs['features']})")
        for m, r in fs["summary"].items():
            print(f"  {m:32s} {r['reached_day3_mean']:.3f} | stayers {r['stayers_mean']:.3f} | "
                  f"gain {r['gain_over_linear']:+.3f}, higher in {int(r['folds_higher'])} of 5 folds")
    print(f"wrote {SUMMARY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
