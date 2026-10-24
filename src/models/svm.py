"""A linear SVM that predicts the rule label from the observation window,
trained on confident labels (Objective 3).

Where this sits (``src/evaluation/split.py``): step 4, tuned with the CV
folds of the training players; the test players are scored once, at the end,
and only with ``--final``.

1. **Players.** ``svm.population``: by default the cohort players who reached
   active day 3 (the prediction point). Every positive stayed, so has three
   observation days; a player with fewer is known to be negative, but only
   after 21 days, and the frequency features need three days. Players who
   never reach day 3 are never scored; on the whole cohort they would rank
   last, which leaves PRAUC unchanged.
2. **Target.** The chosen rule (``labelling.rule``) on each player's outcome
   window; players who did not stay are negatives (#14). Validation folds and
   test players are scored against it.
3. **Training labels** (training players only). The rule is trusted at both
   ends of the unusualness score (``src/labelling/unusualness.py``): flagged
   stayers among the most unusual ``q`` are positives; unflagged stayers among
   the most typical ``q``, and every non-stayer, are negatives; other stayers
   are unlabelled. ``q = 1`` labels everyone by the rule (rules-only).
4. **Self-training** or not: the SVM labels the unlabelled players outside its
   margin and is refitted, until none is added; ``drop`` leaves them out.
5. **Features.** Named sets of observation-window features
   (``svm.feature_sets``, ``src/features/observation.py``), z-scored on the
   training players of each fit. The ``main`` set is behaviour only, with
   nothing the rules threshold; the ``reference`` set adds the rules' own
   quantities (stake sizes, net loss, session length), to show how much of
   the prediction is their early values.
6. **CV.** For every C x q x unlabelled handling, fit on four folds and score
   the fifth against the rule label of *every* validation player, as average
   precision (PRAUC), in each view (players who reached day 3; stayers; and
   the whole cohort when it is trained on). The setting with the best mean
   PRAUC in ``select_on`` is chosen, for each feature set.
7. **Final models.** Refitted on all training players; each model's
   out-of-fold decisions calibrate a probability (Platt scaling).

Writes:
    models/svm_linear.joblib            the main and reference models (scaler, SVM,
                                        calibration, features, settings)
    data/processed/svm_oof.parquet      out-of-fold decisions of every training player
    reports/07_svm_summary.json         labels, each set's CV grid, choice, weights,
                                        calibration, baselines (and the test, with --final)

Usage:
    python -m src.models.svm            CV, choice and final fit (no test players)
    python -m src.models.svm --final    also scores the test players, once
"""
from __future__ import annotations

import argparse
import itertools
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
from src.labelling import markers, unusualness

MODEL = PROJECT_ROOT / "models" / "svm_linear.joblib"
OOF = PROCESSED_DIR / "svm_oof.parquet"
SUMMARY = PROJECT_ROOT / "reports" / "07_svm_summary.json"
VIEWS = ["cohort", "reached_day3", "stayers"]


def rule_label(players: pd.DataFrame, rule: str) -> pd.Series:
    """The rule on each player's outcome triggers (non-stayers: all False)."""
    t = players[[f"outcome_{m}" for m in markers.MARKERS]].fillna(False).astype(bool)
    t.columns = markers.MARKERS
    return markers.RULES[rule](t).rename("y")


def views(players: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cohort": True,
            "reached_day3": players["active_days_in_sample"] >= 3,
            "stayers": players["stayed"].astype(bool),
        },
        index=players.index,
    )


def used_views(cfg: dict) -> list[str]:
    """With players who reached day 3 only, the cohort view is the same players."""
    return ["reached_day3", "stayers"] if cfg["population"] == "reached_day3" else VIEWS


def population(cohort: pd.DataFrame, cfg: dict, part: str) -> pd.DataFrame:
    """The ``part`` ("train" or "test") players the SVM is fitted or scored on."""
    p = cohort[cohort["set"].eq(part)]
    if cfg["population"] == "reached_day3":
        p = p[p["active_days_in_sample"] >= 3]
    return p


def training_labels(y: pd.Series, stayed: pd.Series, score: pd.Series, q: float) -> pd.Series:
    """1 / 0 / NaN (unlabelled) for the players in ``y``. ``score`` covers the
    stayers; the cut-offs are its q-quantiles among the stayers in ``y``."""
    s = score.reindex(y.index[stayed])
    hi, lo = s >= s.quantile(1 - q), s <= s.quantile(q)
    lab = pd.Series(np.nan, index=y.index)
    lab[~stayed] = 0.0
    lab[hi.index[hi & y.reindex(hi.index)]] = 1.0
    lab[lo.index[lo & ~y.reindex(lo.index)]] = 0.0
    return lab


def _svm(C: float, cfg: dict) -> LinearSVC:
    return LinearSVC(C=C, class_weight=cfg["class_weight"], dual="auto", max_iter=cfg["max_iter"], random_state=0)


def fit(X: pd.DataFrame, lab: pd.Series, C: float, unlabelled: str, cfg: dict):
    """Scaler (on every player in ``X``) and SVM, with self-training or not.
    Returns the scaler, the SVM and what self-training added."""
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    known = lab.notna().to_numpy()
    Zl, yl = Z[known], lab.to_numpy()[known].astype(int)
    Zu = Z[~known] if unlabelled == "self_train" else Z[:0]
    svm = _svm(C, cfg).fit(Zl, yl)
    added = {"iterations": 0, "positives": 0, "negatives": 0, "left_unlabelled": int(len(Zu))}
    st = cfg["self_training"]
    for _ in range(st["max_iter"]):
        if not len(Zu):
            break
        f = svm.decision_function(Zu)
        sure = np.abs(f) >= st["margin"]
        if not sure.any():
            break
        Zl, yl = np.vstack([Zl, Zu[sure]]), np.concatenate([yl, (f[sure] > 0).astype(int)])
        added["iterations"] += 1
        added["positives"] += int((f[sure] > 0).sum())
        added["negatives"] += int((f[sure] <= 0).sum())
        Zu = Zu[~sure]
        svm = _svm(C, cfg).fit(Zl, yl)
    added["left_unlabelled"] = int(len(Zu))
    return scaler, svm, added


def decision(scaler: StandardScaler, svm: LinearSVC, X: pd.DataFrame) -> np.ndarray:
    return svm.decision_function(scaler.transform(X))


def prauc(y: pd.Series, s, mask: pd.Series) -> float:
    y, s = y[mask.to_numpy()], np.asarray(s)[mask.to_numpy()]
    return float(average_precision_score(y, s)) if y.any() else np.nan


def grid(cfg: dict, q_grid: list[float]) -> list[dict]:
    """Every setting; with q = 1 nobody is unlabelled, so only one handling."""
    out = []
    for q, C, unl in itertools.product(q_grid, cfg["C_grid"], cfg["unlabelled_grid"]):
        if q >= 1 and unl != cfg["unlabelled_grid"][0]:
            continue
        out.append({"q": q, "C": C, "unlabelled": unl if q < 1 else "none"})
    return out


def _handling(g) -> str:
    return g["unlabelled"] if g["q"] < 1 else "drop"


def cross_validate(X, y, players, score, cfg, q_grid):
    """PRAUC of every setting on every validation fold and view, plus the
    out-of-fold decisions of every setting."""
    v = views(players)
    rows, oof = [], {}
    for f in sorted(players["fold"].unique()):
        tr, va = players.index[players["fold"].ne(f)], players.index[players["fold"].eq(f)]
        for g in grid(cfg, q_grid):
            lab = training_labels(y[tr], players.loc[tr, "stayed"].astype(bool), score, g["q"])
            scaler, svm, added = fit(X.loc[tr], lab, g["C"], _handling(g), cfg)
            d = decision(scaler, svm, X.loc[va])
            key = (g["q"], g["C"], g["unlabelled"])
            oof.setdefault(key, pd.Series(np.nan, index=players.index)).loc[va] = d
            rows.append(g | {"fold": int(f), "labelled": int(lab.notna().sum()), "positives": int((lab == 1).sum()),
                             "self_added_pos": added["positives"], "self_added_neg": added["negatives"]}
                        | {f"prauc_{w}": prauc(y[va], d, v.loc[va, w]) for w in VIEWS})
    return pd.DataFrame(rows), oof


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    keys = ["q", "C", "unlabelled"]
    agg = cv.groupby(keys)[[f"prauc_{w}" for w in VIEWS]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    extra = cv.groupby(keys)[["labelled", "positives", "self_added_pos", "self_added_neg"]].mean()
    return agg.join(extra).reset_index()


def trivial_baselines(X, y, players, views_: list[str]) -> dict:
    """Scores that need no fitting, out of fold: what single features give."""
    v = views(players)
    scores = {
        "bets per active day": X["bets_per_day_log10"],
        "sooner return (minus days between)": -X["days_between_log10"],
        "largest stake": X["stake_max_log10"],
    }
    if "cohort" in views_:
        scores["reached day 3"] = v["reached_day3"].astype(float)
    folds = sorted(players["fold"].unique())
    out = {}
    for name, s in scores.items():
        if s.isna().any():
            continue
        out[name] = {w: round(float(np.nanmean([prauc(y[players["fold"].eq(f)], s[players["fold"].eq(f)],
                                                       v.loc[players["fold"].eq(f), w]) for f in folds])), 4)
                     for w in views_}
    out["random (base rate)"] = {w: round(float(y[v[w]].mean()), 4) for w in views_}
    return out


def calibration(d: pd.Series, y: pd.Series) -> LogisticRegression:
    """Platt scaling: P(rule label) from the SVM decision, fitted out of fold."""
    return LogisticRegression().fit(d.to_numpy().reshape(-1, 1), y.to_numpy().astype(int))


def load(params: dict):
    players = pd.read_parquet(split.SPLITS).set_index("player_id")
    X_all = pd.read_parquet(observation.OBSERVATION_FEATURES).set_index("player_id")[observation.FEATURES]
    score = pd.read_parquet(unusualness.UNUSUALNESS).set_index("player_id")[f"score_{params['labelling']['score']}"]
    cohort = players[players["cohort"]]
    y = rule_label(cohort, params["labelling"]["rule"])
    return cohort, X_all.reindex(cohort.index), y, score


def _pick(table: pd.DataFrame, view: str, rules_only: bool = False) -> pd.Series:
    t = table[table["q"] >= 1] if rules_only else table
    return t.sort_values(f"prauc_{view}_mean", ascending=False).iloc[0]


def run_set(name: str, X_all, y, train, score, cfg, lcfg) -> dict:
    """CV, choice and final fit for one feature set."""
    cols = cfg["feature_sets"][name]
    X = X_all.loc[train.index, cols]
    if X.isna().any().any():
        raise ValueError(f"{name}: training players with missing features (population {cfg['population']})")
    ytr, stayed = y.loc[train.index], train["stayed"].astype(bool)
    cv, oof = cross_validate(X, ytr, train, score, cfg, lcfg["q_grid"])
    table = summarise_cv(cv)
    vw, pick = used_views(cfg), cfg["select_on"]
    best, rules = _pick(table, pick), _pick(table, pick, rules_only=True)

    scaler, svm, added = fit(X, training_labels(ytr, stayed, score, best["q"]), best["C"], _handling(best), cfg)
    key, key_rules = (best["q"], best["C"], best["unlabelled"]), (rules["q"], rules["C"], rules["unlabelled"])
    platt = calibration(oof[key].loc[train.index], ytr)
    signs = []
    for f in sorted(train["fold"].unique()):
        tr = train.index[train["fold"].ne(f)]
        _, s_f, _ = fit(X.loc[tr], training_labels(ytr[tr], stayed[tr], score, best["q"]), best["C"], _handling(best), cfg)
        signs.append(np.sign(s_f.coef_[0]))
    prauc_cols = [c for c in table.columns if c.startswith("prauc_")]
    return {
        "summary": {
            "features": list(cols),
            "cv": table.round({c: 4 for c in prauc_cols}).to_dict(orient="records"),
            "chosen": {"q": float(best["q"]), "C": float(best["C"]), "unlabelled": best["unlabelled"]}
            | {f"prauc_{w}": round(float(best[f"prauc_{w}_mean"]), 4) for w in vw}
            | {f"prauc_{w}_sd": round(float(best[f"prauc_{w}_std"]), 4) for w in vw},
            "rules_only": {"q": 1.0, "C": float(rules["C"])}
            | {f"prauc_{w}": round(float(rules[f"prauc_{w}_mean"]), 4) for w in vw},
            "final_model": {
                "self_training": added,
                "coefficients": pd.Series(svm.coef_[0], index=cols).round(4).to_dict(),
                "sign_agreement_across_folds": pd.Series(np.abs(np.mean(signs, axis=0)), index=cols).round(2).to_dict(),
                "platt": {"slope": round(float(platt.coef_[0][0]), 4), "intercept": round(float(platt.intercept_[0]), 4)},
            },
        },
        "model": {"scaler": scaler, "svm": svm, "platt": platt, "features": list(cols),
                  "settings": {"q": float(best["q"]), "C": float(best["C"]), "unlabelled": best["unlabelled"]}},
        "rules_C": float(rules["C"]),
        "oof": oof[key].loc[train.index],
        "oof_rules": oof[key_rules].loc[train.index],
    }


def build(params: dict, final: bool = False):
    cfg, lcfg = params["svm"], params["labelling"]
    cohort, X_all, y, score = load(params)
    train = population(cohort, cfg, "train")
    ytr, v = y.loc[train.index], views(train)
    vw = used_views(cfg)

    runs = {name: run_set(name, X_all, y, train, score, cfg, lcfg) for name in (cfg["main"], cfg["reference"])}
    labels = {str(q): training_labels(ytr, train["stayed"].astype(bool), score, q) for q in lcfg["q_grid"]}
    summary = {
        "rule": lcfg["rule"],
        "score": lcfg["score"],
        "population": cfg["population"],
        "selected_on": cfg["select_on"],
        "views": vw,
        "main": cfg["main"],
        "reference": cfg["reference"],
        "training": {
            "players": int(len(train)),
            "positives": int(ytr.sum()),
            "base_rate": {w: round(float(ytr[v[w]].mean()), 4) for w in vw},
            "players_per_view": {w: int(v[w].sum()) for w in vw},
        },
        "labels_by_q": {q: {"positives": int((lab == 1).sum()), "negatives": int((lab == 0).sum()),
                            "unlabelled": int(lab.isna().sum())} for q, lab in labels.items()},
        "trivial_baselines": trivial_baselines(X_all.loc[train.index], ytr, train, vw),
        "models": {name: r["summary"] for name, r in runs.items()},
    }
    oof_table = pd.DataFrame({"fold": train["fold"], "y": ytr, **{w: v[w] for w in VIEWS}})
    for name, r in runs.items():
        oof_table[f"decision_{name}"] = r["oof"]
        oof_table[f"decision_{name}_rules_only"] = r["oof_rules"]
    models = {name: r["model"] for name, r in runs.items()} | {"main": cfg["main"], "reference": cfg["reference"],
                                                                "rule": lcfg["rule"], "population": cfg["population"]}
    if final:
        summary["test"] = evaluate_test(X_all, y, cohort, runs, train, score, cfg)
    return models, oof_table, summary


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


def evaluate_test(X_all, y, cohort, runs, train, score, cfg) -> dict:
    """The one evaluation on the test players: each feature set's chosen model
    and the main set's rules-only model, in each view, with bootstrap intervals."""
    test = population(cohort, cfg, "test")
    v, ytest = views(test), y.loc[test.index]
    main = runs[cfg["main"]]
    cols = main["model"]["features"]
    lab = training_labels(y.loc[train.index], train["stayed"].astype(bool), score, 1.0)
    s_r, m_r, _ = fit(X_all.loc[train.index, cols], lab, main["rules_C"], "drop", cfg)
    scorers = {f"{name} (chosen)": (r["model"]["scaler"], r["model"]["svm"], r["model"]["features"]) for name, r in runs.items()}
    scorers[f"{cfg['main']} (rules only)"] = (s_r, m_r, cols)
    out = {}
    for name, (sc, sv, fcols) in scorers.items():
        d = decision(sc, sv, X_all.loc[test.index, fcols])
        out[name] = {}
        for w in used_views(cfg):
            m = v[w].to_numpy()
            lo, hi = bootstrap(ytest[m], d[m], cfg.get("bootstrap", 1000), cfg.get("seed", 42))
            out[name][w] = {"prauc": round(prauc(ytest, d, v[w]), 4), "ci95": [round(lo, 4), round(hi, 4)],
                            "players": int(m.sum()), "positives": int(ytest[m].sum())}
    return out


def write(models, oof_table, summary) -> None:
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, MODEL)
    oof_table.rename_axis("player_id").reset_index().to_parquet(OOF, index=False)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="also score the test players (do this once)")
    args = ap.parse_args()

    params = load_config(split.MODEL_PARAMS)
    models, oof_table, summary = build(params, final=args.final)
    write(models, oof_table, summary)

    print(f"rule: {summary['rule']} | population {summary['population']}: {summary['training']['players']:,} "
          f"training players, {summary['training']['positives']} positives | base rates "
          + ", ".join(f"{w} {b:.3f}" for w, b in summary["training"]["base_rate"].items()))
    for name, m in summary["models"].items():
        c, r = m["chosen"], m["rules_only"]
        role = "main" if name == summary["main"] else "reference"
        print(f"[{role}: {name}, {len(m['features'])} features] chosen q {c['q']}, C {c['C']}, {c['unlabelled']} | CV PRAUC "
              + ", ".join(f"{w} {c[f'prauc_{w}']:.3f}" for w in summary["views"])
              + f" | rules only (C {r['C']}): " + ", ".join(f"{w} {r[f'prauc_{w}']:.3f}" for w in summary["views"]))
    if "test" in summary:
        for name, res in summary["test"].items():
            print(f"TEST {name}: " + ", ".join(f"{w} {x['prauc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
                                               for w, x in res.items()))
    for path in (MODEL, OOF, SUMMARY):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
