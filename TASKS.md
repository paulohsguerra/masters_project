# Next steps

Working plan for the CCT Masters project (semi-supervised ML pipeline for problem
gambling detection). Deadline: **17 December 2026**. October is the artefact
crunch; Nov–Dec is refinement + writing.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done

---

## 1. Data in, then look at it hard  `[x]` (2026-09-28)
Everything downstream depends on this. Highest-leverage unblock.

- [x] Acquire the Scholten, Zendle & Walker dataset (OSF `10.17605/OSF.IO/8BFYJ`)
      into `data/raw/`. 7 raw parts (~735 MB, 2,232,741 rows) + measures_table +
      authors' notebook. Schema: player_id, provider (dice2win/etheroll/fck),
      game_type, bet_size, payout_size, bet_time/payout_time, ...
- [x] Clean in `src/data/clean.py` → `data/interim/clean_bets.parquet`.
      **FCK machine-generated coin-flip removed at the PLAYER level** (authors'
      "human players = non-fck-flip players" rule). Validated: reproduces the
      proposal's exact **1,743,478 bets / 10,357 players** (13,877 bot players
      dropped). Mode is configurable (`--mode transactions` keeps the players).
- [x] Preprocessing notebook (`notebooks/00_preprocessing.ipynb`, executed; run it
      first). Cleaning, data-quality checks and ETH→GBP conversion, with narrative
      and sources → `data/interim/clean_bets_gbp.parquet`. (2026-10-10)
- [x] EDA notebook (`notebooks/01_eda.ipynb`, executed) + figures. Findings:
  - [x] temporal coverage: data spans **Aug 2018 – Mar 2020**; but median player
        span is ~4 hours and **53.7% bet on a single day only** → rolling-window
        design must target the active subset; CV split = forward-in-time on `bet_time`.
  - [x] player sparsity is severe: **median 11 bets/player**; only **35.3% have
        >= 30 bets** → candidate minimum-activity threshold >= 30 bets.
  - [x] positive-rate proxy (no labels yet): top-decile freq AND loss among
        active players ~**1.7%** → confirms severe imbalance → PRAUC over AUROC.

> **Open design decision surfaced:** the RQ targets *emerging* problem gambling
> (needs temporal trajectory), but most players are single-session. Feature
> engineering + labelling must decide how to treat one-session players
> (exclude? separate handling?). Flagged for step 2/3.

## 2. Feature engineering (Objective 1) → `src/features/`  `[x]` (2026-10-07)
RQ is about *emerging* harm — favour trajectory over static aggregates
(escalation in stake, rising frequency, loss-chasing over rolling windows).

Build: `python -m src.features.build`. All choices are in `config/features.yaml`.
Counts are in `reports/02_features_summary.json`.

- [x] Player-level features (`player_features.py` → `player_features.parquet`,
      10,357 players):
  - volume, stake level and variability, win probability (risk taking),
    breadth (games/providers);
  - trajectory: daily-bet CV, wagered/bets/active-day slopes;
  - a noisy chasing proxy: stake up after a loss vs after a win, within a
    session.
- [x] Window design is explicit and reproducible:
  - Named windows of player-relative 24 h days. Defaults follow #14:
    `observation` = days 1–3, `outcome` = days 4–10.
  - Each block uses only its own bets, so there is no leakage between
    observation and outcome.
  - `<window>__complete` flags right-censoring at the end of the data.
  - Sessions break after more than 60 min without a bet (#14).
- [x] Replication inputs for **Sándor & Bakó 2024 [#14]**
      (`sandor_bako.py` → `sandor_bako_2024.parquet`):
  - Follows the authors' R code (switches for the paper-text variants).
  - **Validated:** it reproduces their Tables 1 and 3 exactly on their Zenodo
    data (`python -m src.features.validate_sandor_bako`).
  - On this data, five 21-day samples give cohorts of 240–366 players with
    30–40% retention (paper: 445–2,263 players, 14–35%).
- [x] Replication inputs for **Auer & Griffiths 2024 [#3]**
      (`auer_griffiths.py` → `auer_griffiths_2024.parquet`):
  - 8 of 14 features. The other 6 need deposit or balance data.
  - Q1 2019 cluster window and Q2 2019 stability window.
  - Cohort of 451 players (1,951 without the "registered before" proxy).
  - 66% are inactive in Q2, against 17% in the paper.

> **Carry into step 3:**
> - The clustering itself (z-score + trimmed k-means k=2 for #14; min-max +
>   k-means k=6 for #3) still needs to be run.
> - Then compare against #14 Table 2.
> - Decide how NaN day-gaps (single-day players) enter #3's k-means. The paper
>   is silent on this.
> - Decide a minimum-activity rule for the project cohort.

## 3. Labelling (Objective 2) → `src/labelling/`  `[ ]`
Riskiest, most novel part.

- [x] Derive thresholds from the literature first — refs 4/5/6 (Gambling
      Commission) + 12 (BetBuddy). Concrete, cited values into
      `config/regulatory_thresholds.yaml` (each value traceable to a source).
      (2026-10-09) Explained in `references/thresholds.md`. Money is in GBP at
      each bet's daily ETH/GBP rate (`src/data/eth_gbp.py`).
  - Finding: the #5 rule "one strong marker or several weaker" flags 23% of
    players, far above the 4–9% band. "Net loss > £500/30 d AND > 6 h in a
    day" flags 5.6%, and stays at 4.2–7.9% for £150–£1,000. → decide the rule.
  - Triggers t1–t5 per player (diary numbering): `python -m src.labelling.markers` →
    `markers.parquet` + `reports/03_markers_summary.json`. The candidate
    rules are in `markers.RULES`.
  - Trigger variants (`notebooks/01_risk_labels.ipynb`, 2026-10-10): T1 at session
    gaps of 15/30/60 min flags 22.9/29.6/35.4%; T2 moves with the gap too
    (5.9/8.4/11.1%). T5 overall vs top 5% in ≥ 1 calendar month: 518 vs 574
    players, 474 in both. → choose the session gap, and T5 overall or monthly.
    Per-player variants: `data/processed/trigger_variants.parquet`.
- [ ] Pin down how DBSCAN + rules combine. Scale features; justify `eps`
      (k-distance plot); state the risk-assignment logic explicitly.

## 4. Modelling (Objective 3) → `src/models/`  `[ ]`
- [ ] Define precisely what makes it *semi-supervised* (confident-subset +
      propagation? label propagation? DBSCAN core-vs-noise as labelled seed?).
      This is the crux of the methodology chapter.
- [ ] Scale features (SVM is scale-sensitive); handle imbalance
      (`class_weight='balanced'` and/or `imbalanced-learn`); calibrate scores.

## 5. Evaluation (Objective 4) → `src/evaluation/`  `[ ]`
- [x] Train/test split and CV folds (2026-10-11; redesigned 2026-10-12):
      `python -m src.evaluation.split`, `notebooks/02_train_test_split.ipynb`.
  - Order: rule triggers T1-T4 (fixed thresholds) -> split -> everything fitted
    (T5 cutoff, rule choice, scaler, DBSCAN, SVM) on training players only.
  - Design = Sándor & Bakó [#14] on each player's own clock: a day is a UTC
    date; the sample is the 21 days from the first observed bet; features from
    active days 1-3, labels from active days 4-10 inside the sample. `stayed` =
    #14's `label_stay`; non-stayers get every trigger False (#14's
    `label_addict = FALSE`). One row per player.
  - Cohort: sample inside the data, >= 3 bets in it, not left-censored (30 d):
    6,811 players (1,609 stayed, 23.6%). Train 5,445 / test 1,366; 5 folds.
    The 280 left-censored eligible players also get a set, so the margin can
    vary (0/30/60 d sensitivity in the notebook).
  - Stratified on the outcome T1-T4 pattern x stayed. Chosen over 30 seeds
    against no stratification, the pattern alone and finer activity tiers.
    Largest train-test gap over the cohort: 0.49 pp (stayed); any rule 0.10 pp.
  - T5 cutoff fitted on training stayers: 826.8 ETH (791.6 if test included).
  - Andersson et al. [#2] design removed (circular with rule labels).
  - No calendar out-of-time test (user decision). This is a limitation.
- [ ] Step 3: choose the labelling rule from the **training-player** rates
      (notebook section 6.1, `rule_rates_train` in `reports/04_splits_summary.json`).
      If a threshold or the session gap changes, rerun the split first.
- [ ] Rebuild `src/features/player_features.py` on the split's windows (it still
      uses 24 h days 1-3 / 4-10).
- [ ] Leakage in the next steps: features from the `observation` window only;
      fit the scaler and DBSCAN on `set == "train"` only; tune with
      `PredefinedSplit(fold)`. Verify before trusting any number.
- [ ] Report PRAUC (primary) + precision/recall by player segment, with
      player-level bootstrap CIs: on the whole cohort (#14's framing) and on
      stayers only (risk given return). Only 328 test players stayed.
- [ ] Rerun the headline PRAUC with left-censoring margins of 0 / 30 / 60 days.
- [ ] Compare vs three baselines (note Andersson et al. use operator labels +
      ROC/F1, a weaker comparator than Sándor & Bakó).

---

## Design risks to get ahead of (surface in the viva)
- **Label circularity** — SVM may just re-learn the rules it was trained on.
  Show the SVM adds value (generalisation, soft scores, feature combinations).
- **No clinical ground truth** — PRAUC measures agreement with *derived* labels,
  not diagnosed harm. State as a headline limitation.

## Writing in parallel (Oct onwards) → `dissertation/`
- [ ] Draft Methodology + finish Literature Review in October while design
      decisions are fresh.
