"""A linear SVM that scores each player at their third active day (Objectives 4
and 5; M1, M3, M4).

Where this sits (``src/evaluation/split.py``): tuned with the CV folds of the
training players; the test players are scored once, at the end, and only with
``--final``.

1. **Players.** Cohort players who reached active day 3, the prediction point.
   Every positive stayed, so has three observation days; a player with fewer is
   known to be negative, but only after 21 days, and the frequency features
   need three days. Players who never reach day 3 are never scored; on the
   whole cohort they would rank last, which leaves PRAUC unchanged.
2. **Target.** ``markers.RULE`` on each player's outcome window (active days
   4-10); players who did not stay are negatives (#14).
3. **Features.** ``observation.FEATURES``: behaviour only, nothing the rule
   thresholds. z-scored on the training players of each fit.
4. **CV.** For every C in ``C_grid``, fit on four folds and score the fifth as
   average precision (PRAUC), on every validation player and on the stayers
   among them. The C with the best mean PRAUC is chosen.
5. **Final model.** Refitted on all training players. Its weights are on
   z-scores, so each one reads as the change in score per SD of its feature;
   the summary also gives how often each weight's sign agrees across folds.
   Platt scaling on the chosen C's out-of-fold decisions turns a score into a
   probability of meeting the rule.
6. **Baselines** (Objective 5). The base rate (a random score's PRAUC) and one
   feature on its own (``baseline_feature``), out of fold and, with
   ``--final``, on the test players.

Writes:
    models/svm_linear.joblib            scaler, SVM, calibration, features, C
    data/processed/svm_oof.parquet      out-of-fold decisions of every training player
    reports/07_svm_summary.json         labels, the CV grid, the choice, weights,
                                        calibration, baselines (and the test, with --final)

Usage:
    python -m src.models.svm            CV, choice and final fit (no test players)
    python -m src.models.svm --final    also scores the test players, once
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.evaluation import split
from src.features import observation
from src.features.common import PROCESSED_DIR, PROJECT_ROOT, load_config
from src.labelling import markers

MODEL = PROJECT_ROOT / "models" / "svm_linear.joblib"
OOF = PROCESSED_DIR / "svm_oof.parquet"
SUMMARY = PROJECT_ROOT / "reports" / "07_svm_summary.json"
VIEWS = ["reached_day3", "stayers"]


def rule_label(players: pd.DataFrame) -> pd.Series:
    """The rule on each player's outcome triggers (non-stayers: all False)."""
    t = players[[f"outcome_{m}" for m in markers.MARKERS]].fillna(False).astype(bool)
    t.columns = markers.MARKERS
    return markers.rule(t).rename("y")


def prediction_point(cohort: pd.DataFrame, part: str) -> pd.DataFrame:
    """The ``part`` ("train" or "test") players who reached active day 3."""
    return cohort[cohort["set"].eq(part) & (cohort["active_days_in_sample"] >= 3)]


def views(players: pd.DataFrame) -> pd.DataFrame:
    """Who each PRAUC is computed on: every player scored, and the stayers."""
    return pd.DataFrame({"reached_day3": True, "stayers": players["stayed"].astype(bool)}, index=players.index)


def fit(X: pd.DataFrame, y: pd.Series, C: float, cfg: dict) -> tuple[StandardScaler, LinearSVC]:
    """Scaler and SVM, both fitted on ``X``."""
    scaler = StandardScaler().fit(X)
    svm = LinearSVC(C=C, class_weight=cfg["class_weight"], dual="auto", max_iter=cfg["max_iter"], random_state=0)
    return scaler, svm.fit(scaler.transform(X), y.to_numpy().astype(int))


def decision(scaler: StandardScaler, svm: LinearSVC, X: pd.DataFrame) -> np.ndarray:
    return svm.decision_function(scaler.transform(X))


def prauc(y: pd.Series, s, mask: pd.Series) -> float:
    y, s = y[mask.to_numpy()], np.asarray(s)[mask.to_numpy()]
    return float(average_precision_score(y, s)) if y.any() else np.nan


def cross_validate(X: pd.DataFrame, y: pd.Series, players: pd.DataFrame, cfg: dict):
    """PRAUC of every C on every validation fold and view; the out-of-fold
    decisions and the per-fold weights of every C."""
    v = views(players)
    rows, oof, coefs = [], {}, {}
    for f in sorted(players["fold"].unique()):
        tr, va = players.index[players["fold"].ne(f)], players.index[players["fold"].eq(f)]
        for C in cfg["C_grid"]:
            scaler, svm = fit(X.loc[tr], y[tr], C, cfg)
            d = decision(scaler, svm, X.loc[va])
            oof.setdefault(C, pd.Series(np.nan, index=players.index)).loc[va] = d
            coefs.setdefault(C, []).append(svm.coef_[0])
            rows.append({"C": C, "fold": int(f)} | {f"prauc_{w}": prauc(y[va], d, v.loc[va, w]) for w in VIEWS})
    return pd.DataFrame(rows), oof, coefs


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    agg = cv.groupby("C")[[f"prauc_{w}" for w in VIEWS]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def baselines(x: pd.Series, y: pd.Series, players: pd.DataFrame) -> dict:
    """What needs no fitting, out of fold: one feature as the score, and the
    base rate (the PRAUC of a random score)."""
    v = views(players)
    folds = [players["fold"].eq(f) for f in sorted(players["fold"].unique())]
    return {
        f"single feature ({x.name})": {
            w: round(float(np.nanmean([prauc(y[m], x[m], v.loc[m, w]) for m in folds])), 4) for w in VIEWS
        },
        "random (base rate)": {w: round(float(y[v[w]].mean()), 4) for w in VIEWS},
    }


def calibration(d: pd.Series, y: pd.Series) -> LogisticRegression:
    """Platt scaling: P(rule label) from the SVM decision, fitted out of fold."""
    return LogisticRegression().fit(d.to_numpy().reshape(-1, 1), y.to_numpy().astype(int))


def probability(model: dict, X: pd.DataFrame) -> np.ndarray:
    """The calibrated probability of meeting the rule, for each row of ``X``."""
    d = decision(model["scaler"], model["svm"], X[model["features"]])
    return model["platt"].predict_proba(d.reshape(-1, 1))[:, 1]


def load():
    players = pd.read_parquet(split.SPLITS).set_index("player_id")
    X_all = pd.read_parquet(observation.OBSERVATION_FEATURES).set_index("player_id")[observation.FEATURES]
    cohort = players[players["cohort"]]
    return cohort, X_all.reindex(cohort.index), rule_label(cohort)


def build(params: dict, final: bool = False):
    cfg = params["svm"]
    cohort, X_all, y = load()
    train = prediction_point(cohort, "train")
    X, ytr, v = X_all.loc[train.index], y.loc[train.index], views(train)
    if X.isna().any().any():
        raise ValueError("training players with missing features")
    cols = list(X.columns)

    cv, oof, coefs = cross_validate(X, ytr, train, cfg)
    table = summarise_cv(cv)
    best = table.sort_values("prauc_reached_day3_mean", ascending=False).iloc[0]
    C = float(best["C"])
    scaler, svm = fit(X, ytr, C, cfg)
    platt = calibration(oof[C], ytr)
    model = {"scaler": scaler, "svm": svm, "platt": platt, "features": cols, "C": C, "rule": markers.RULE}

    summary = {
        "rule": markers.RULE,
        "features": cols,
        "training": {
            "players": int(len(train)),
            "positives": int(ytr.sum()),
            "players_per_view": {w: int(v[w].sum()) for w in VIEWS},
            "base_rate": {w: round(float(ytr[v[w]].mean()), 4) for w in VIEWS},
        },
        "cv": table.round({col: 4 for col in table.columns if col.startswith("prauc_")}).to_dict(orient="records"),
        "chosen": {"C": C}
        | {f"prauc_{w}": round(float(best[f"prauc_{w}_mean"]), 4) for w in VIEWS}
        | {f"prauc_{w}_sd": round(float(best[f"prauc_{w}_std"]), 4) for w in VIEWS},
        "baselines": baselines(X[cfg["baseline_feature"]], ytr, train),
        "final_model": {
            "weights": pd.Series(svm.coef_[0], index=cols).round(4).to_dict(),
            "intercept": round(float(svm.intercept_[0]), 4),
            "sign_agreement_across_folds": pd.Series(np.abs(np.mean(np.sign(coefs[C]), axis=0)), index=cols)
            .round(2).to_dict(),
            "platt": {"slope": round(float(platt.coef_[0][0]), 4), "intercept": round(float(platt.intercept_[0]), 4)},
        },
    }
    oof_table = pd.DataFrame({"fold": train["fold"], "y": ytr, **{w: v[w] for w in VIEWS}, "decision": oof[C]})
    if final:
        summary["test"] = evaluate_test(X_all, y, cohort, model, cfg)
    return model, oof_table, summary


def bootstrap(y: pd.Series, s: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    """95% interval of PRAUC, resampling players."""
    rng = np.random.default_rng(seed)
    yv, sv = y.to_numpy(), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(yv), len(yv))
        if yv[i].any():
            vals.append(average_precision_score(yv[i], sv[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_test(X_all: pd.DataFrame, y: pd.Series, cohort: pd.DataFrame, model: dict, cfg: dict) -> dict:
    """The one evaluation on the test players, in each view: the SVM and the
    single feature with bootstrap intervals, and the base rate."""
    test = prediction_point(cohort, "test")
    v, ytest, X = views(test), y.loc[test.index], X_all.loc[test.index]
    scores = {
        "svm": decision(model["scaler"], model["svm"], X[model["features"]]),
        f"single feature ({cfg['baseline_feature']})": X[cfg["baseline_feature"]].to_numpy(),
    }
    out = {}
    for name, s in scores.items():
        out[name] = {}
        for w in VIEWS:
            m = v[w].to_numpy()
            lo, hi = bootstrap(ytest[m], s[m], cfg["bootstrap"], cfg["seed"])
            out[name][w] = {"prauc": round(prauc(ytest, s, v[w]), 4), "ci95": [round(lo, 4), round(hi, 4)],
                            "players": int(m.sum()), "positives": int(ytest[m].sum())}
    out["random (base rate)"] = {w: round(float(ytest[v[w]].mean()), 4) for w in VIEWS}
    return out


def write(model: dict, oof_table: pd.DataFrame, summary: dict) -> None:
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL)
    oof_table.rename_axis("player_id").reset_index().to_parquet(OOF, index=False)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="also score the test players (do this once)")
    args = ap.parse_args()

    params = load_config(split.MODEL_PARAMS)
    model, oof_table, summary = build(params, final=args.final)
    write(model, oof_table, summary)

    t, c = summary["training"], summary["chosen"]
    print(f"rule: {summary['rule']} | {t['players']:,} training players, {t['positives']} positives | base rates "
          + ", ".join(f"{w} {b:.3f}" for w, b in t["base_rate"].items()))
    print(f"chosen C {c['C']} | CV PRAUC " + ", ".join(f"{w} {c[f'prauc_{w}']:.3f}" for w in VIEWS))
    for name, b in summary["baselines"].items():
        print(f"  {name}: " + ", ".join(f"{w} {x:.3f}" for w, x in b.items()))
    if "test" in summary:
        for name, res in summary["test"].items():
            if isinstance(next(iter(res.values())), dict):
                print(f"TEST {name}: " + ", ".join(f"{w} {x['prauc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
                                                   for w, x in res.items()))
            else:
                print(f"TEST {name}: " + ", ".join(f"{w} {x:.3f}" for w, x in res.items()))
    for path in (MODEL, OOF, SUMMARY):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
