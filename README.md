# Predicting regulatory risk from a new player's first three active days

This repository is the artefact for my dissertation: the code, notebooks and outputs
behind every figure the dissertation reports.

## Research question and artefact

Are a new player's first three active days of betting behaviour, without account or
demographic data, enough for a casino operator to predict whether they will meet
regulatory risk thresholds over their next seven active days?

The artefact is a data model for in-house analysts at online gambling operators. From
raw bet records it:

1. cleans bets from three casinos into one schema, with amounts in GBP at each bet's
   daily rate;
2. labels each player against four thresholds published by the Gambling Commission and
   other regulators, combined into the rule `(T4 and T2) or (T3 and T1)`;
3. tests with DBSCAN whether risky players form a distinct group;
4. trains a linear SVM that scores each player at their third active day, with weights
   an analyst can read.

The data are public: Scholten, Zendle and Walker (2020), 1,743,478 bets from 10,357
addresses at three cryptocurrency casinos, 2018–2020.

## The notebooks

The notebooks are numbered in the order they run and explain each step as they go.
They are saved with their outputs, so you can read them without running anything.

**00_preprocessing:** removes 13,877 machine-generated FCK coin-flip accounts, checks
data quality, and converts every amount from ETH to GBP at the rate for that bet's day,
so that UK money thresholds apply.

**01_eda:** profiles how long players are observed, how many bets each places and how
skewed spending is. Most players are sparse (median 11 bets; 54% active on one day),
which sets the cohort's minimum-activity rule and supports PRAUC over AUROC.

**02_risk_labels:** builds the four triggers (T1 long session, T2 long time spent
gambling, T3 extremely heavy loss, T4 heavy loss) from their published thresholds and
compares variants of each. It ends with two decisions: a 15-minute gap between sessions,
and a combination of triggers rather than any one alone.

**03_train_test_split:** puts every player on their own clock, following Sándor and Bakó
(2024): active days 1–3 are observed and days 4–10 predicted, within 21 days of the first
bet. Before anything is fitted, 20% of the 6,811-player cohort is held out for testing
and the rest split into five stratified folds. It ends with leakage checks.

**04_cluster:** DBSCAN on eight outcome-window features of the 1,285 training players
who stayed. It finds one dense cluster and 27 noise players at all 12 settings tried.
The noise holds 5% of flagged players, so there is no distinct risky group.

**05_svm:** trains a linear SVM on 12 behaviour features from days 1–3 that leave out
every quantity the rule measures. It tests and rejects the proposal's semi-supervised
labels and a smaller feature set, shows the weights and their sign agreement across
folds, checks the probabilities, and compares results with the baselines and published
studies.

## Guidance

### Reading the work

- For the results, start with notebook 05 §§7–11. Notebooks 00–04 show how they were
  reached.
- Every figure quoted in a notebook is also written to a JSON file in `reports/`, one
  per stage, so each claim can be checked against the run that produced it. Test-set
  results are in the `test` block of `reports/05_svm_summary.json`.
- The logic lives in `src/`, one module per stage; the notebooks call it.

### Reproducing the results

You need Python 3.12 or later (developed on 3.14) and about 1 GB of disk space. The
raw data are too large to commit, so the first step downloads them from OSF and checks
each file's md5. After that the notebooks are the pipeline: each runs its stage's code
from `src/` and writes the files the next one reads.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data.download         # raw data from OSF -> data/raw/
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb   # 00 to 05 in order
python -m src.models.svm --final    # score the test players
```

You can also open the notebooks in Jupyter and run 00 to 05 in order. Seeds are fixed
in `config/model_params.yaml`.

The test players are scored by a separate command on purpose. The design treats them as
scored once, after every modelling choice was fixed on the training folds. Run it after
notebook 05, which rewrites `reports/05_svm_summary.json` without the test block.
