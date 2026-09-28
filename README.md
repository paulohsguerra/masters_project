# A Semi-Supervised Machine Learning Pipeline for Problem Gambling Detection in Online Cryptocurrency Gambling

**Student ID:** 24065403
**Module:** CCT Masters Project (UFCE9T-60-M)
**Assessment 1:** approved (pass/fail — passed, submitted 25 June 2026)
**Final submission deadline:** 17 December 2026

## Research question

Whether betting behaviour alone, without demographic data, is enough to detect
emerging problem gambling.

## Artefact

A semi-supervised pipeline:

```
raw transactions
      │
      ▼
feature engineering        ──►  player-level behavioural features
      │
      ▼
DBSCAN clustering
      │
      ▼
rule-based labelling       ──►  risk labels (regulatory thresholds)
      │
      ▼
SVM classifier             ──►  player-level risk output
```

Deep neural networks were ruled out: the unit of analysis is the player
(~10,000 cases) and interpretability is a hard requirement.

## Objectives

1. **Feature engineering** — engineer player-level behavioural features
   (proportion of active days, bets per active day, bet-size and frequency
   variability over rolling windows) from raw transactions. → `src/features/`
2. **Labelling** — derive risk labels combining DBSCAN clustering with
   rule-based thresholds from regulatory guidance. → `src/labelling/`
3. **Modelling** — design, build, and train the artefact: a semi-supervised
   SVM classifier. → `src/models/`
4. **Evaluation** — evaluate using PRAUC under leakage-free time-series
   cross-validation. → `src/evaluation/`

## Evaluation approach

- **Primary metric:** PRAUC (chosen over AUROC for severe class imbalance).
- **Temporal train/test split** to prevent leakage.
- Report precision, recall, and PRAUC by player segment.
- **Target band:** PRAUC 0.55–0.75, calibrated against three literature
  baselines (see `references/references.md`):
  - Sándor and Bakó (2024): PRAUC 0.58–0.74 (cluster-derived labels, crypto data).
  - Jiao, Wong-Padoongpatt and Yang (2024): PRAUC ~0.53–0.74 (SVM, behavioural markers).
  - Andersson et al. (2025): ROC AUC ~0.61, F1 0.76–0.81 (XGBoost, operator-labelled data).

## Dataset

Scholten, Zendle and Walker (2020): 1,743,478 bets, 10,357 addresses, three
cryptocurrency casinos (Etheroll, Dice2Win, FCK). No demographics.
See `data/README.md` for provenance and the FCK coin-flip cleaning note.

## Repository layout

```
config/          pipeline configuration (regulatory thresholds, model params)
data/
  raw/           original immutable dataset (never edited)
  interim/       cleaned data (e.g. FCK machine-generated bets removed)
  processed/     player-level feature and label tables
  external/      regulatory reference material
notebooks/       exploratory / narrative notebooks (EDA, prototyping)
src/
  data/          acquisition and cleaning
  features/      objective 1 — feature engineering
  labelling/     objective 2 — DBSCAN + rule-based labelling
  models/        objective 3 — SVM classifier
  evaluation/    objective 4 — PRAUC, time-series CV
models/          serialised trained model artefacts
reports/
  figures/       generated plots and tables
references/      approved bibliography (UWE Harvard)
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
