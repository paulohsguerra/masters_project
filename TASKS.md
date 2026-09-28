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

## 2. Feature engineering (Objective 1) → `src/features/`  `[ ]`
RQ is about *emerging* harm — favour trajectory over static aggregates
(escalation in stake, rising frequency, loss-chasing over rolling windows).

- [ ] Player-level features: proportion of active days, bets per active day,
      bet-size variability, frequency variability — over rolling windows.
- [ ] Make rolling-window design explicit and reproducible.
- [ ] Output player-level table → `data/processed/`.

## 3. Labelling (Objective 2) → `src/labelling/`  `[ ]`
Riskiest, most novel part.

- [ ] Derive thresholds from the literature first — refs 4/5/6 (Gambling
      Commission) + 12 (BetBuddy). Concrete, cited values into
      `config/regulatory_thresholds.yaml` (each value traceable to a source).
- [ ] Pin down how DBSCAN + rules combine. Scale features; justify `eps`
      (k-distance plot); state the risk-assignment logic explicitly.

## 4. Modelling (Objective 3) → `src/models/`  `[ ]`
- [ ] Define precisely what makes it *semi-supervised* (confident-subset +
      propagation? label propagation? DBSCAN core-vs-noise as labelled seed?).
      This is the crux of the methodology chapter.
- [ ] Scale features (SVM is scale-sensitive); handle imbalance
      (`class_weight='balanced'` and/or `imbalanced-learn`); calibrate scores.

## 5. Evaluation (Objective 4) → `src/evaluation/`  `[ ]`
- [ ] Prevent leakage: rolling-window features must not use future rows; use a
      genuine forward-in-time split (`TimeSeriesSplit`). Verify before trusting
      any number.
- [ ] Report PRAUC (primary) + precision/recall by player segment.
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
