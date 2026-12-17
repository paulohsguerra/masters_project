# Next steps

Working plan for the CCT Masters project. Deadline: **17 December 2026**.
Scope: the five objectives and the MoSCoW requirements in `README.md`.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done

The full working log up to the streamlining (k-means baseline, DBSCAN rounds 3–4, the
unusualness score and semi-supervised labels, the reference "mirror" model, nested
feature selection, non-linear checks, the Sándor & Bakó and Auer & Griffiths
replications) is in git history at commit `a829893`.

---

## Data  `[x]`
- [x] Scholten, Zendle & Walker data (OSF `10.17605/OSF.IO/8BFYJ`) cleaned in
      `src/data/clean.py`: FCK coin-flip players removed at the player level; reproduces
      **1,743,478 bets / 10,357 players** (S1: one schema for the three casinos).
- [x] ETH→GBP at each bet's daily rate (`src/data/eth_gbp.py`,
      `notebooks/00_preprocessing.ipynb`); EDA in `notebooks/01_eda.ipynb`.

## Objective 1 — thresholds and the rule (M2)  `[x]`
- [x] T1–T4 with sources in `config/regulatory_thresholds.yaml` and
      `references/thresholds.md`; trigger variants in `notebooks/02_risk_labels.ipynb`.
- [x] Rule: `(t4 and t2) or (t3 and t1)` (`markers.RULE`; §4.1). On the training cohort
      4.6%, inside the 4–9% band; 249 training / 63 test positives.
- [x] Session gap 15 min instead of #14's 60 (`config/features.yaml`; chosen in
      `notebooks/02_risk_labels.ipynb` §6, 2026-11-17). Rule kept as the conservative
      choice: 11.3% on whole histories, against 4.6% for T4 and T2 alone.

## Evaluation design (M4)  `[x]`
- [x] `src/evaluation/split.py`, `notebooks/03_train_test_split.ipynb`: each player's own
      clock (#14's design), observation = active days 1–3, outcome = 4–10, inside 21 days.
      Cohort 6,811; train 5,449 / test 1,362; 5 folds, stratified on the T1–T4 pattern ×
      stayed. Everything fitted (scalers, DBSCAN, SVM) uses training players.

## Objective 2 — DBSCAN (C1)  `[x]`
- [x] `src/labelling/cluster.py`, `notebooks/04_cluster.ipynb`: #14's 8 features over the
      outcome window of the 1,285 training stayers. **One dense cluster** (1,234 core,
      24 border) and 27 noise players (big stakes) at every one of 12 settings. Noise is
      44% flagged but holds 5% of the 249 flagged: no distinct risky group.

## Objectives 3 and 4 — features and the SVM (M1, M3)  `[x]`
- [x] `src/features/observation.py`: 12 behaviour features from active days 1–3; none of
      the quantities the rule thresholds, and no day count (the leak).
- [x] `src/models/svm.py`, `notebooks/05_svm.ipynb`: linear SVM on players who reached
      day 3 (1,881; all 249 positives), C by CV (10), Platt probabilities. CV PRAUC
      **0.401 ± 0.027** (stayers 0.482); bets per day alone 0.351; random 0.132.
- [x] Semi-supervised step re-tested (2026-11-27; `src/models/semi_supervised.py`,
      `05_svm.ipynb` §4): confident positives = flagged *and* DBSCAN noise, negatives =
      unflagged in the cluster or did not stay, DBSCAN refitted in each fold. 12 of 249
      positives at DBSCAN's own setting; CV PRAUC **0.329 ± 0.066** against 0.401 (lower
      in 4 of 5 folds); 0.262–0.386 over the 12 DBSCAN settings; self-training adds
      nothing. The SVM stays rule-supervised.
- [x] Nested feature selection re-tested (2026-11-27; `src/models/selection.py`,
      `05_svm.ipynb` §6): forward and backward stepwise 0.404 (7–10 features kept),
      L1 0.401, against 0.401 for all 12; gain within the fold SD (0.027), sign varies by
      fold, lower among stayers. All 12 kept. Stake volatility dropped by both stepwise
      searches in every fold (post hoc without it: 0.407, flattered).

## Objective 5 — evaluation  `[~]`
- [x] Whole pipeline re-run from the OSF download after the streamlining (2026-11-16;
      `python -m src.data.download` onwards, notebooks 00–05 executed). Everything up
      to and including DBSCAN reproduces the October run exactly. The SVM moves in the
      third decimal (0.4401 → 0.4406): the two chasing metrics rank tied values and
      shifted slightly with the Python/library versions; the code is unchanged.
- [x] Re-run with the 15-min session gap (2026-11-17): `src.evaluation.split` onwards and
      notebooks 02–05. `split.stratify_key` now folds a too-small `rare` pool into the
      nearest stratum (one `0111` player at this gap).
- [ ] **Test evaluation, once:** `python -m src.models.svm --final`. PRAUC on players
      who reached day 3 and on stayers, with bootstrap CIs, against the base rate and
      bets per day alone. Only 63 test positives.
- [ ] Compare against the comparable studies (README): #14 0.58–0.74, Jiao et al.
      0.53–0.74, Andersson et al. ROC AUC 0.61 (operator labels; weaker comparator).

---

## Design risks to address in the viva
- **Label circularity:** the features leave out every quantity the rule thresholds
  (`references/thresholds.md` §6), so the SVM cannot restate the label.
- **No clinical ground truth:** PRAUC measures agreement with a derived label, not
  diagnosed harm. State as a headline limitation.
- **Not UK players:** pseudonymous addresses; the UK thresholds are a reference point.

## Writing → `dissertation/`
- [ ] Methodology, results and evaluation chapters.
