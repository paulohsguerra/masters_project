# Predicting regulatory risk from a new player's first three active days

**Student ID:** 24065403
**Module:** CCT Masters Project (UFCE9T-60-M)
**Assessment 1:** approved (pass/fail — passed, submitted 25 June 2026)
**Final submission deadline:** 17 December 2026

## Research question

Are a new player's first three active days of betting behaviour, without account or
demographic data, enough for a casino operator to predict whether they will meet
regulatory risk thresholds over their next seven active days?

## Artefact

A data model for in-house data analysts at online gambling operators. It turns bet
records into one row per player, labels players against regulatory thresholds, and
trains an interpretable classifier that scores each player at their third active day.

```
raw bets (Etheroll, Dice2Win, FCK)
      │  src/data/clean.py, src/data/eth_gbp.py, notebooks/00_preprocessing.ipynb
      ▼
one schema, GBP at each bet's daily rate
      │  src/evaluation/split.py
      ▼
each player's own clock: active days 1-3 (observation) and 4-10 (outcome),
held-out test players and CV folds, rule label on the outcome window
      │                                      │
      │  src/features/observation.py         │  src/labelling/cluster.py
      ▼                                      ▼
behaviour features, days 1-3           DBSCAN check: is there a distinct
      │                                risky group? (reported; its noise
      │                                tests semi-supervised labels)
      │  src/models/svm.py
      ▼
linear SVM: readable weights, a probability per player, PRAUC on held-out players
```

| ID | Requirement | Where |
|---|---|---|
| M1 | Score players from their first three active days | `src/features/observation.py`, `src/models/svm.py` |
| M2 | Label players with regulatory thresholds, each traceable to its source | `config/regulatory_thresholds.yaml`, `references/thresholds.md`, `src/labelling/markers.py` |
| M3 | Explain each score through readable weights | `src/models/svm.py` (weights on z-scores, sign agreement across folds) |
| M4 | Evaluate by PRAUC on players held out before any fitting | `src/evaluation/split.py`, `python -m src.models.svm --final` |
| S1 | Hold bets from every platform in one schema | `src/data/clean.py` |
| S2 | Scale to millions of players | untested: the public data hold 10,357 players |
| C1 | Find a distinct risky group with DBSCAN | `src/labelling/cluster.py` |

Won't have this time: a user interface or real-time service; deposit, account or
demographic data; deep neural networks.

## Objectives

1. **Thresholds and rule.** Compile the numeric thresholds published by the Gambling
   Commission and its advisers (and other regulators where UK guidance is silent) and
   combine them into a labelling rule: `(t4 and t2) or (t3 and t1)`.
   → `config/regulatory_thresholds.yaml`, `src/labelling/markers.py`,
   `notebooks/02_risk_labels.ipynb`
2. **DBSCAN.** Test whether a distinct group of risky players exists, and whether its
   structure lines up with the rule label. → `src/labelling/cluster.py`,
   `notebooks/04_cluster.ipynb`
3. **Features.** Behaviour from each player's first three active days only, leaving out
   the quantities the thresholds measure. → `src/features/observation.py`
4. **Classifier.** A linear SVM that gives a probability of reaching a threshold,
   trained on the rule label; the proposal's semi-supervised labels (the rule trusted
   only where DBSCAN marks noise) are tested and rejected.
   → `src/models/svm.py`, `src/models/semi_supervised.py`, `notebooks/05_svm.ipynb`
5. **Evaluation.** PRAUC on held-out players, against the base rate, a single-feature
   baseline (bets per active day) and comparable studies. → `src/evaluation/split.py`,
   `src/models/svm.py`

## Running the pipeline

```bash
python -m src.data.download              # OSF files, md5-checked -> data/raw/
python -m src.data.clean                 # data/raw/*.csv -> data/interim/clean_bets.parquet
# python -m src.data.eth_gbp             # only to refresh the committed ETH->GBP rates
# notebooks/00_preprocessing.ipynb       # -> data/interim/clean_bets_gbp.parquet
python -m src.evaluation.split           # player clock, rule label, train/test and CV folds
python -m src.features.observation       # behaviour features from active days 1-3
python -m src.labelling.cluster          # DBSCAN check on the outcome window (C1)
python -m src.models.svm                 # CV, choice of C, final fit, calibration
python -m src.models.semi_supervised     # check: SVM on rule + DBSCAN-noise labels
python -m src.models.svm --final         # score the test players: run once
python -m pytest                         # unit tests
```

The notebooks run the same stages and explain them; execute them in order:

| Notebook | Stage |
|---|---|
| `00_preprocessing` | cleaning and ETH→GBP conversion (writes `clean_bets_gbp.parquet`) |
| `01_eda` | exploratory data analysis (needs `python -m src.data.clean`) |
| `02_risk_labels` | the triggers T1–T4 and their variants |
| `03_train_test_split` | the player clock, labels, split and folds |
| `04_cluster` | DBSCAN on the outcome window |
| `05_svm` | the SVM, the semi-supervised check, its weights, probabilities and baselines (run `python -m src.features.observation` first) |

`project_diary.ipynb` holds the original notes on the rule-based labelling.

## Evaluation approach

- **Primary metric:** PRAUC (chosen over AUROC for severe class imbalance).
- **Player-level hold-out:** 20% of players are test players before anything is fitted;
  the training players carry 5 stratified CV folds.
- PRAUC is reported on players who reached day 3 and on stayers, with player-level
  bootstrap intervals on the test set.
- **Baselines:** the base rate and bets per active day alone.
- **Comparable studies** (see `references/references.md`), a target band of PRAUC
  0.55–0.75:
  - Sándor and Bakó (2024): PRAUC 0.58–0.74 (cluster-derived labels, crypto data).
  - Jiao, Wong-Padoongpatt and Yang (2024): PRAUC ~0.53–0.74 (SVM, behavioural markers).
  - Andersson et al. (2025): ROC AUC ~0.61, F1 0.76–0.81 (XGBoost, operator-labelled data).

## Dataset

Scholten, Zendle and Walker (2020): 1,743,478 bets, 10,357 addresses, three
cryptocurrency casinos (Etheroll, Dice2Win, FCK), August 2018 to March 2020. No
deposits, accounts or demographics. See `data/README.md` for provenance and the FCK
coin-flip cleaning note.

## Repository layout

```
config/          thresholds (with sources), feature settings, model parameters
data/
  raw/           original immutable dataset (never edited)
  interim/       cleaned bets, in GBP, and on each player's own clock
  processed/     player-level tables: split, features, clusters, SVM decisions
  external/      exchange rates
notebooks/       narrative notebooks, one per stage (00-05)
src/
  data/          cleaning and ETH->GBP conversion
  evaluation/    player clock, rule label, train/test split and folds
  features/      behaviour features from the observation window
  labelling/     regulatory triggers and the rule; the DBSCAN check
  models/        the linear SVM
models/          the trained model
reports/         run summaries (JSON) and figures
references/      approved bibliography (UWE Harvard) and threshold rationale
dissertation/    dissertation manuscript and drafts
tests/           unit tests
```

## Indicative project plan (Gantt)

| Phase | Jul | Aug | Sep | Oct | Nov | Dec |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Data acquisition, cleaning, EDA | ■ | ■ | | | | |
| Feature engineering | | ■ | ■ | | | |
| DBSCAN clustering and labelling | | | ■ | | | |
| SVM training (time-series CV) | | | ■ | ■ | | |
| Evaluation and baseline comparison | | | | ■ | | |
| Refinement and error analysis | | | | ■ | ■ | |
| Dissertation writing | | | | ■ | ■ | ■ |
| Final submission 17 Dec 2026 | | | | | | ■ |

## Environment

Python project. Install dependencies with:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
