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
>   k-means k=6 for #3) still needs to be run. **#14: done (2026-10-19)**, see
>   step 3 below; #3 still to do.
> - Then compare against #14 Table 2. **Done:** Table 3 intensive share in all
>   5 samples, Table 2 medians in 4 of 5 (D differs).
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
- [x] Clustering in three rounds (2026-10-17/19): `python -m src.labelling.cluster`,
      `notebooks/03_cluster.ipynb`. Training players only; #14's 8 clustering
      features over the outcome window of the 1,281 training stayers, z-scored.
      Rounds are set in `config/model_params.yaml` (`clustering.rounds`).
- Round 1, the baseline: #14's trimmed k-means (k = 2, trim 1%, 100 runs;
  ported from `trimcluster::trimkmeans`). The intensive cluster is named by
  rule (higher median bets); #14 names it by hand.
  - Port checked on #14's own data (`python -m src.features.validate_sandor_bako`):
    intensive share matches Table 3 in all 5 samples; Table 2 medians in 4 of 5
    (D: 123 vs 105 games, same solution on every seed).
  - Result: 584 casual, 685 intensive (53% of stayers, 12.6% of the training
    cohort; #14: 6–17%), 12 trimmed. Split along activity (bets, days), not
    stake. Weak: silhouette 0.24 (best of k = 2–6), Dunn 0.04 (k = 5 best).
    Very stable across folds (Jaccard 0.96–1.00).
  - Rule overlay: intensive holds 87% of any-rule flagged players, but only 63%
    of intensive players are flagged. The 12 trimmed players are the biggest
    bettors, 11 are flagged and all are DBSCAN noise, yet #14's code labels
    them not intensive.
- Round 2: DBSCAN on all 8 features. `min_samples` 16 (2 × features); `eps`
  2.08 from the knee of the k-distance plot.
  - Result: **one** dense cluster (1,198 core + 48 border) and 35 noise players
    (2.7%). One cluster at every setting tried (`min_samples` 8–32 × eps
    0.75–1.25 × knee). Noise = big stakes (typical ~52 ETH vs 0.1 ETH in core).
  - Rule overlay: 94% of noise is flagged by any rule, but noise holds only 33
    of its 497 flagged players; 430 flagged players are core. T5 lines up best
    (29 of 65 are noise); T2 does not (11% of noise vs 20% of core).
  - Stable: refitting without each fold, noise Jaccard 0.78–0.94.
- Round 3: DBSCAN without collinear features (`reduced` in `config/model_params.yaml`):
    `ngames`, `ndays`, `bet_max_log10`, `payout_total`. Drops `bet_mean_log10`
    (r = 0.79 with `bet_max_log10`; max VIF 5.3 → 2.0). `min_samples` 8,
    eps 0.90. Same picture: one cluster (1,223 core + 18 border) + 40 noise
    (3.1%); 33 of round 2's 35 noise players again (Jaccard 0.79). Noise leans
    more on net payout. Steadier across folds (Jaccard 0.87–0.91).
    → choose the round together with the combination rule.
- Round 4: DBSCAN on new features for length of play and value of bets
  (`play` in `config/model_params.yaml`; 2026-10-19): bets per active day,
  active days, median session minutes (60-min gap), typical stake and its SD
  (log10 GBP). Overlaps T1/T2/T5 by choice (one feature alone: AUC 0.92–0.95).
  `min_samples` 10, eps 1.13. Same picture: one cluster (1,160 core + 70
  border) + 51 noise (4.0%), again the big stakes (~£1,700 vs £13); long
  players stay in the core (T2 flags 22% of core, 1 of 51 noise). Bets/day
  and session length correlate 0.85; dropping either keeps one cluster but
  moves the noise (Jaccard 0.58–0.62). Fold Jaccard 0.67–0.90.
- [x] Unusualness score instead of clusters (2026-10-19): `python -m src.labelling.unusualness`,
      `notebooks/04_unusualness.ipynb`. Mean distance to the 16 nearest other
      training stayers on #14's 8 z-scored features (self excluded; the
      continuous form of DBSCAN's density criterion). Training players only;
      never an SVM input.
  - Any rule: AUC 0.74, PRAUC 0.64 (random 0.39); flagged share rises from 2%
    (most typical decile) to 77% (most unusual); T5 AUC 0.93. Contains DBSCAN's
    noise (all at the 97th percentile+) and k-means's trimmed players.
  - Partly measures distance from casual play (casual players crowd together).
    No direction: 29 of the 129 most unusual are unflagged (small, lucky or
    eccentric players).
  - k 5–60 barely matters (rank corr. 0.96–0.99); fold refits rank corr. 0.99.
  - Round 2 of the score (2026-10-19) on 03's round-3 features (`reduced`, k = 8):
    agrees more with the rules (any rule AUC 0.79, PRAUC 0.72; T3 0.81) but less
    with the time rules (T1 0.68, T2 0.67). The gain is net payout: its size
    alone gives AUC 0.89, and without it the score falls to 0.59, so the
    agreement is partly built in. The two scores rank players differently
    (rank corr. 0.53; top 10% Jaccard 0.39). Round 1 = more independent check,
    round 2 = closer match. → choose the score with the step-3 rule.
  - For step 3, option (b): confident positives = flagged & most unusual q%,
    negatives = unflagged & most typical q%, rest unlabelled for
    self-training; at q = 25%: 209 / 284 / 788. Compare with a rules-only SVM.
- [x] How the clustering + rules combine (2026-10-19): the rule is
      `(t4 and t2) or (t3 and t1)` (added to `markers.RULES`; rationale in
      `references/thresholds.md` §4.1; 6.4% of the training cohort, 349 / 88
      positives). Training labels trust the rule at both ends of the round-1
      unusualness score: flagged and among the most unusual q → positive;
      unflagged and among the most typical q → negative; non-stayers negative;
      other stayers unlabelled. q tuned by CV (`05_svm.ipynb`).

## 4. Modelling (Objective 3) → `src/models/`  `[ ]`
- [x] Linear SVM, CV-tuned (2026-10-19): `python -m src.models.svm`,
      `notebooks/05_svm.ipynb`. Features from the observation window only
      (`python -m src.features.observation`), incl. two chasing metrics after
      Auer & Griffiths (2023): metric 1 as published; metric 2 at bet level
      (return of a bet vs log change to the next stake). Semi-supervised =
      confident labels from the unusualness score (q), with optional
      self-training (margin-based). Scaler in each fit; `class_weight`
      balanced; Platt calibration on out-of-fold decisions.
  - **Leak found and handled:** every positive has 3 observation days, so fewer
    days = certainly negative (known only after 21 days; #14 has it too). The
    first fit rebuilt the day count from total bets + bets/day (weights +7.6 /
    −6.6): total bets dropped; settings chosen on the reached-day-3 view.
  - CV (reached day 3, base 0.186): every setting 0.487–0.515 (fold SD 0.03).
    Chosen q 25%, C 1e-4, unlabelled dropped: 0.515 (stayers 0.613, cohort
    0.366); rules only (q 100%) 0.507 / 0.608 / 0.356. Beats rules-only in all 5
    folds by 0.002–0.017, but chosen among 56 settings. Self-training adds
    nothing. Best single feature (largest stake) 0.394.
  - Training only on reached-day-3 players: 0.525 vs 0.515 (within noise);
    switch with `svm.population: reached_day3`.
  - Weights: sessions/day, typical & largest stake, bets/day, rising bets
    raise risk; early net *winners* are riskier; chasing 2 right sign, small;
    chasing 1 nothing.
- [x] **Features no longer mirror the label** (2026-10-19). Main model =
      behaviour only (12 features after Playtech/BetBuddy [#12] + chasing):
      bets/day (deposit proxy), sessions/day, days between active days,
      frequency increase, trend consistency of daily bets, number of games,
      stake volatility, pace, chasing 1 & 2. No stake sizes, net loss or
      session length (the rules' quantities); session time per day left out
      (r 0.91 with bets/day, reproduces T2 at AUC 0.82, adds nothing). The old
      set is kept as the `mirror` reference model.
  - Trained on players who reached active day 3 (1,877; all 349 positives):
    the frequency features need three days, and it removes the leak.
  - CV (reached day 3, base 0.186): behaviour 0.440 ± 0.020 (stayers 0.554);
    mirror 0.525 (stayers 0.620), better in every fold by 0.05–0.13. Best
    single feature (bets/day) 0.385.
  - **Semi-supervised step: negative finding.** For the behaviour model the
    rule as it is (q 100%) is best; trusting only confident labels lowers PRAUC
    (q 10%: 0.36). Self-training adds nothing. Report it as such.
  - Benchmark: behaviour stayers 0.554 at the 0.55 floor; reached day 3 below.
    Like for like, the pipeline on #14's label with the day count recoverable
    gets 0.614 (inside #14's 0.58–0.74), without it 0.421.
  - Weights: bets/day ≫ trend, sooner return, pace, sessions/day, stake
    volatility; chasing 2 expected sign, 7th of 12. #2's loss-chasing measure
    is an undefined operator table (not reproducible).
- [x] **Feature selection: keep all 12** (2026-10-19): `python -m
      src.models.selection` → `reports/08_feature_selection_summary.json`,
      `05_svm.ipynb` §5. Nested (selection and its inner 5-fold CV on the four
      training folds; scored once on the held-out fold). Outer PRAUC: all 12
      0.440; forward stepwise 0.424 (~7 kept); backward 0.424 (~7); L1 SVM
      0.435 (~11). Forward ≤ all 12 in every fold; backward above it in one
      fold by 0.004. Inner-CV curve is flat after 5–9 features, and the picked
      subsets are unstable (days between kept in 1–2 folds of 5). Stable core:
      bets/day and daily-bets trend in every fold by every method.
- [x] **Non-linear check: stay linear** (2026-10-19): `python -m
      src.models.nonlinear` → `reports/09_nonlinear_summary.json`,
      `05_svm.ipynb` §6. Nested as §5; linear SVM tuned the same way (0.437).
      Main features, gain over linear: degree-2 kernel +0.012 (all 5 folds,
      0.001–0.018), RBF +0.005, + squares 0.000, + all degree-2 terms −0.006,
      gradient boosting −0.011 (ceiling check, erratic). Reference features:
      RBF +0.011, others ≤ 0. Report: a degree-2 kernel adds about 0.01 and
      gradient boosting nothing, so the linearity assumption costs little.
      Non-linear models are not scored on the test set.
- [ ] **Test evaluation, once:** `python -m src.models.svm --final` (behaviour,
      mirror and behaviour rules-only; reached day 3 and stayers; bootstrap
      CIs). Not run yet.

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
- [x] Step 3: labelling rule chosen from training rates (2026-10-19, above).
- [x] Observation-window features on the split's windows:
      `src/features/observation.py` (supersedes `player_features.py` for the SVM).
- [x] Leakage: observation-window features only; scaler, clustering, score and
      SVM fitted on training players; CV on the predefined folds. The day-count
      leak is documented in `05_svm.ipynb` §3.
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
