# Approved reference list

18 sources, UWE Harvard. #1–#16 match the Assessment 1 approved list; #17 was added on 10 October 2026; #18 was added on 16 November 2026.

| # | Authors | Year | DOI / note |
|---|---|---|---|
| 1 | Advisory Board for Safer Gambling | 2021 | Progress Report on the National Strategy to Reduce Gambling Harms – Year Two (regulatory context) |
| 2 | Andersson, Carlbring, Lyon, Bermell and Lindner | 2025 | 10.1556/2006.2025.00013 |
| 3 | Auer and Griffiths | 2024 | 10.1080/16066359.2023.2264763 |
| 4 | Gambling Commission | no date | Detection of harms |
| 5 | Gambling Commission | 2023 | Customer interaction guidance |
| 6 | Gambling Commission | 2025 | Adverse consequences |
| 7 | Jiao, Wong-Padoongpatt and Yang | 2024 | 10.48550/arXiv.2403.15962 |
| 8 | Kesaite, Wardle and Rossow | 2024 | 10.1080/16066359.2023.2238608 |
| 9 | Kozak et al. | 2025 | 10.1142/S2196888825500034 |
| 10 | Marionneau, Ristolainen and Roukka | 2025 | 10.1016/j.chbr.2025.100644 |
| 11 | Office for Health Improvement and Disparities | 2023 | Gambling-related harms evidence review |
| 12 | Playtech Protect | 2021 | BetBuddy behavioural markers |
| 13 | Regan et al. | 2022 | 10.1016/S2468-2667(22)00137-2 |
| 14 | Sándor and Bakó | 2024 | 10.1007/s10899-024-10297-4 |
| 15 | Scholten, Walker and Zendle | 2020 | 10.17605/OSF.IO/8BFYJ (dataset) |
| 16 | Scholten, Zendle and Walker | 2020 | 10.1371/journal.pone.0240693 (PLOS ONE) |
| 17 | Gambling Commission | 2024 | LCCP SR Code 3.4.4, Financial vulnerability check (licence condition) |
| 18 | Braverman and Shaffer | 2012 | 10.1093/eurpub/ckp232 (behavioural markers from the first bets; minimum-activity cohort) |

## Baselines for the PRAUC target band (0.55–0.75)

- **Sándor and Bakó (2024)** — PRAUC 0.58–0.74 (cluster-derived labels, crypto data). [#14]
- **Jiao, Wong-Padoongpatt and Yang (2024)** — PRAUC ~0.53–0.74 (SVM, behavioural markers). [#7]
- **Andersson et al. (2025)** — ROC AUC ~0.61, F1 0.76–0.81 (XGBoost, operator-labelled data). The F1 is about the all-positive baseline at the ~68% test prevalence implied by their Table 1. [#2]

## Labelling and cohort methods in the approved sources

Checked 2026-10-07. Access is marked per source: **full** means the full text was read, **abstract** means only the abstract was available. Figures marked *(own check)* were computed on `data/raw/` with `src/data/clean.py`. They are not stated in the source.

### Overview

| # | Source | Kind | Where labels come from | Unsupervised step | Cohort rule | Access |
|---|---|---|---|---|---|---|
| 14 | Sándor & Bakó 2024 | Empirical, crypto | Clusters | Trimmed k-means, k=2 | Bet on days 3–10 after first bet | full |
| 3 | Auer & Griffiths 2024 | Empirical, clustering | Clusters, interpreted by the authors | k-means, k=6 | ≥1 bet Jan–Mar 2023, registered before 2023 (N=150,895) | full |
| 2 | Andersson et al. 2025 | Empirical ML | Operator's manual RG assessments | Hierarchical on SHAP values, post hoc (2 groups) | Flagged/at-risk players (N=35,048) | full |
| 7 | Jiao et al. 2024 | Empirical ML | Operator's RG-programme flags | None | Two bwin datasets (N=4,056 and 4,132); no rule stated | full |
| 9 | Kozak et al. 2025 | Empirical ML, sports betting | Not verified | Possibly clustering (unconfirmed) | Not verified | abstract |
| 15, 16 | Scholten et al. 2020 | Dataset + descriptive | None (top 5% by total wagered only) | None | Every address; FCK coin-flip addresses removed (N=10,357) | full |
| 8 | Kesaite et al. 2024 | Systematic review | Self-report screens (PGSI, SOGS, BBGS) | n/a | n/a | full |
| 10 | Marionneau et al. 2025 | Scoping review | Mixed: survey 12/22, self-exclusion 4–5, clustering 10/31 | n/a | n/a | full |
| 1, 4, 5, 6, 11, 12, 13 | Regulatory / grey | Markers, definitions, prevalence | n/a | n/a | n/a | see below |

Only #14 and #3 use clustering to create the risk groups. Both chose k partly by judgement and named the clusters by interpretation. Neither has a ground-truth check.

### Sándor and Bakó (2024) [#14] — closest methodological analogue
- **Dataset:** SatoshiDice (Bitcoin, 2012–13). It is *not* the Scholten Ethereum-era dataset used in this project. State this explicitly when citing.
- **Unsupervised labelling:** yes, and it is the core method. Clusters replace self-report labels.
- **Cohort rule:** players who bet between day 3 and day 10 after their first bet (retained players, not everyone who bet). Five 21-day samples, 1,002–3,432 users each. Retention 14–35%.
- **Clustering features** (aggregated over days 4–10): number of games (log), active days, sessions per active day, median winning probability, range of winning probability, mean bet (log BTC), max bet (log BTC), total payout (BTC).
- **Model:** trimmed k-means (1% trim), k=2. The paper says k was chosen "Based on measurements of both the Silhouette and Dunn indices" (§2.2), but the code fixes k=2 and computes the indices only for that solution.
- **Code and data:** github.com/sampaat/problem_gambler_prediction (R) and Zenodo 10.5281/zenodo.5600259. The code disagrees with the paper's text in several places, and the code is what produces the published tables:
  - "day" means the k-th distinct UTC date with a bet, not calendar days;
  - cohort entry requires a first bet on days 1–10 of the sample (the text says 12);
  - players need more than 2 bets in the sample;
  - each player's last bet is dropped;
  - features are z-scored before `trimkmeans(k=2, trim=.01, runs=100)`;
  - k=2 is fixed, not selected (see Model above).
- **Replication:** `src/features/sandor_bako.py` reproduces Tables 1 and 3 exactly on the authors' data (`python -m src.features.validate_sandor_bako`).
- **Clustering replication** (checked 2026-10-19): `src/labelling/cluster.py` ports `trimkmeans(k=2, trim=.01, runs=100)`. On the authors' data it matches the Table 3 intensive share in all five samples and the Table 2 cluster medians (games, days, sessions) in four of five; sample D's medians differ (intensive 123 vs 105 games). The code picks the intensive cluster by hand (`addict_clusters <- c(1)`, "this number may change depending on labeling and k"), and trimmed players get `label_addict = FALSE`.
- **Clusters:** two in every sample (casual: ~6–9 games over 1–2 active days; intensive: ~62–303 games over ~6 active days).
- **Contrast with this project:** they use k-means with k=2. This project uses DBSCAN, then rule-based labelling, then a classifier.

### Andersson et al. (2025) [#2] — operator labels (supervised)
- **Unsupervised labelling:** no. Labels come from the operator's manual responsible-gambling risk assessments.
- **Clustering role:** hierarchical clustering (complete linkage, Euclidean) was run post hoc on SHAP values of preliminary models. It only confirmed a two-group structure that justified a binary target.
- **Cohort:** flagged/at-risk players only (n=35,048), not a random sample. The authors state this as a limitation.
- **Model and features:** XGBoost, 25 engineered features (e.g. weekly loss-chasing, net-balance trend, max deposit, session sums, daily total bets).
  - SHAP: "loss chasing behavior weekly log transformed" is one of five features with consistently the highest SHAP values (with net balance trend, max deposit, session sum p25, daily total bets); no rank or direction is given. Checked 2026-10-19: the measure comes from an operator table (`loss_chasing_analysis_results`) that neither the paper nor the code defines, so it cannot be reproduced. The label (operator risk assessments) may itself draw on it.
- **Validation.** Checked 2026-10-09 against the full text (PMC11974417) and the authors' code (github.com/SamAndersson-C/temporal-dynamics-problem-gambling: SQL split scripts, tuning, preprocessing and modelling notebooks). Where the two differ, the code is what produced the results.
  - **Unit:** one row per manual assessment (customer × assessment date). Features aggregate activity up to the assessment date (`b.timestamp <= m.date` in the feature SQL), as the paper says.
  - **Hold-out split:** temporal, cut at **1 June 2022**.
    - Training = assessments on or before that date: 13,926 rows.
    - Test = assessments after it, to July 2023: 1,508 rows in the final test file.
    - Test players who appear anywhere in training are removed, so the hold-out has no player in common with training.
    - Test features use only bets after 1 June 2022, so test players' earlier history is ignored. Training features use history back to 2019.
    - The test bet-feature table the notebook reads (`..._use`) is not defined in the repo.
  - **Positive rate shifts between the two sets:**
    - Training: 51.8% positive (7,210 / 13,926).
    - Test: **68.3%** positive (1,030 / 1,508), printed in the tuning notebook. This matches what Table 1 implies (accuracy = specificity + (recall − specificity) × prevalence gives 68.3% in all four rows).
    - Positive = medium risk or above. Negative = low or minimal.
    - 1,844 training labels are the operator's own RG-model predictions, substituted for "unknown risk" (training only).
  - **Tuning: nested, forward-chaining cross-validation.**
    - Rows are sorted by assessment date. Outer loop: `TimeSeriesSplit(n_splits=3)`; **the paper says 5**. Inner loop: `TimeSeriesSplit(n_splits=3)`.
    - Optuna runs **500 trials** per outer fold (the paper says "up to 1,000"), maximising mean inner-fold F1. The decision threshold (searched over 0.1–0.9) is tuned alongside the XGBoost settings.
    - Inner models early-stop on the same fold they are scored on. The outer refit and the final model use no early stopping.
    - Folds split rows, not players, so one player's repeated assessments can fall on both sides of a fold boundary.
    - The code's "ROC AUC" tuning objective is computed on thresholded 0/1 predictions, which makes it balanced accuracy. Table 1 uses the F1-tuned models.
  - **What the outer loop is used for:** the code keeps the hyperparameters of the single best-scoring outer fold (`best_fold_params`), not an average. The paper does not report outer-fold scores. So the nested loop acts as model selection, and the hold-out is the only unbiased estimate.
  - **Preprocessing fitted on training data only:**
    - log-transform rules;
    - median imputation;
    - GMLVQ and SHAP feature selection, run on an internal random 80/20 split of the training set.

    These run once, before tuning, so the CV folds have already seen feature selection: the CV scores are optimistic, but the hold-out stays clean. The paper's correlation filter is not in the released code. The 30/60/90-day models refit imputation on their truncated training sets, but share a test set imputed with the full-data medians.
  - **Final evaluation:**
    - One XGBoost per training variant (full, 30/60/90-day truncated), with fixed hyperparameters and thresholds of 0.34–0.41, scored once on the hold-out.
    - ROC AUC is computed from probabilities, so it is a genuine AUC.
    - There are no repeats or confidence intervals for the hold-out metrics. The bootstrap CIs are only for slopes across the four truncation variants.
  - **What the Table 1 numbers mean:**
    - F1 ignores true negatives, and the signal is weak, so the tuned thresholds lean toward calling players positive. On a 68%-positive test set this gives specificity 0.04–0.21, and precision (0.69–0.70) barely above the base rate.
    - Predicting everyone positive scores F1 ≈ 0.81. So the reported F1 of 0.76–0.81 is about the no-skill level, and ROC AUC 0.61 is the informative figure.

### Auer and Griffiths (2024) [#3] — k-means "binge gambling" profiles
Title: "An empirical attempt to identify binge gambling utilizing account-based player tracking data". Access: full (NTU IRep), plus the authors' OSF notebook (osf.io/4ub25).
- **Unsupervised labelling:** yes. There is no ground truth. Two of the six clusters are read as "potentially binge" by the authors' judgement.
- **Cohort rule:** one UK online casino. "registered before January 2023 and placed at least one bet between January and March 2023". N=150,895. There is no minimum activity beyond one bet: the median player had 4 gambling days and 5 sessions.
- **Clustering features (14):**
  - Activity and timing: number of gambling days; mean and SD of days between gambling days; total sessions; sessions per day.
  - Stakes and deposits: mean and SD of bet per game; mean and SD of deposit; amount deposited per day; amount bet per day.
  - Chasing / loss-of-control markers: deposits per day; deposits per session; % of sessions ending with a balance under £5.
  - Age and gender were excluded.
- **Model:** sklearn k-means with min-max scaling. The notebook does not set `random_state`, so the clusters cannot be reproduced exactly.
- **Choosing k:** silhouette was best at k=2 (0.515). They chose **k=6** (0.442) because "binge gamblers were not identified by the two-cluster solution". Size, uniqueness and interpretability decided the choice.
- **Clusters:** six. The binge candidates are Cluster 2 (15%) and Cluster 5 (8%). Cluster 5 has a *median* of 1 playing day and 1 session, and a few extreme players drive its mean.
- **Stability:** they applied the model to Apr–Jun 2023. 61% of Cluster 2 and 55% of Cluster 5 stayed in their cluster.
- **Watch out:** the paper has internal inconsistencies, e.g. the abstract and Table 5 disagree on which cluster had 17% inactive.
- **Relevance:** cluster-derived groups with no ground truth, like this project. It also shows the risk of a ≥1-bet cohort: one-day players end up in a "binge" cluster.

### Jiao, Wong-Padoongpatt and Yang (2024) [#7] — operator flags (supervised)
Access: full (arXiv v1, 6 pages; peer-review status not verified).
- **Unsupervised labelling:** no. "the flags of problem gamblers are provided by the Responsible Gambling (RG) program." The share of each flag reason:
  - account closure/reopening for problem gambling: 40–45%
  - limit changes: 15–22%
  - the user reporting a problem: 14–16%
  - blocking games: 13–15%
  - k-means appears only in their literature table.
- **Cohort:** two public bwin.party datasets (Braverman et al. 2013, N=4,056, 102 features; Gray et al. 2012, N=4,132, 27 features). No inclusion rule is stated beyond these datasets. Dataset A's features cover the first 31 days after first deposit.
- **Model:** a 1-D CNN (PGN4) against SVM, DT, RF, AdaBoost and NN.
  - Features are ranked by Pearson correlation with the flag; whether that was computed on training data only is not stated, so leakage is possible.
  - Validation is a single random 25% hold-out.
- **Metrics (PR AUC):**
  - SVM: 0.53–0.74, which is the source of the baseline band above.
  - PGN4: up to 0.77 (dataset A) and 0.90 (dataset B).
  - Positive-class prevalence is not reported.
- **Note for the baseline line:** the labels are operator flags on bwin sports/casino data, not behavioural-marker labels.

### Kozak et al. (2025) [#9] — not verified
"Machine Learning-Based Approach for the Gambling Problem Identification", Vietnam J. Comput. Sci. 13(1):29–55. Authors are from the University of Economics in Katowice and STS S.A., a Polish bookmaker. Access: **abstract only**. The publisher's site blocked automated download even though the paper is listed as gold open access.
- The abstract says anonymised operator data were used "to identify high-risk groups", with results "verified by specialists responsible for identifying gambling problems".
- Label source, clustering method, features, cohort and metrics are all **not verified**. A secondary summary mentions "clusters of users highly prone to PG", but this is unconfirmed.
- **To do:** download the PDF by hand in a browser from worldscientific.com. A related precursor is Jach, Probierz, Kozak et al., ACIIDS 2024 (10.1007/978-981-97-4985-0_21, closed access).

### Scholten, Zendle and Walker (2020) [#16] and dataset [#15]
Access: full (PLOS ONE PDF; the OSF wiki, notebook and `measures_table.csv`).
- **Labels:** none. The authors say: "labelling heuristics for players should also be explored."
  - The only grouping is "heavily involved" bettors: the top 5% by total wagered (n=518 vs 9,839), following LaBrie et al. 2008.
  - The paper does not give the cutoff. The authors' `gamba.top_split` uses `np.percentile(total_wagered, 95)` with a strict `>`.
  - *(own check)* The cutoff is **389.41 ETH**, and the top 5% hold **90.6%** of all money wagered.
- **Cohort:** every address that transacted with the three contracts from each contract's creation to 9 Mar 2020.
  - Raw: 2,232,741 bets from 24,234 addresses. Final: 10,357 players and 1,743,478 bets.
  - There is no minimum on bets, days or amount.
- **FCK coin-flip removal:** the paper says the "coin-flip *transactions*" were discarded. The OSF notebook actually drops every **address** that ever played FCK coin flip.
  - Address-level removal reproduces 10,357 / 1,743,478. Removing only the transactions would leave 10,781 / 2,095,730.
  - `clean.py` already defaults to address level (`mode='players'`). The thesis should state this divergence from the paper's wording.
- **Undocumented FCK rows** *(own check)*: 94,473 FCK bets from 619 addresses have an empty `game_type`. They are missing from the paper's Fig 1 and from the bot tests. **31,120 of them (382 players) remain in the cleaned data.** This is not yet handled in `clean.py`.
- **Measures** (following LaBrie):
  - duration: calendar days from first to last bet, inclusive
  - frequency: betting days ÷ duration × 100
  - bets per betting day
  - mean bet size; total wagered; net loss; % loss
- **Limits stated by the authors:**
  - Bet-payout matching is imperfect and has no reliable time ordering, so they did not attempt order-dependent measures such as loss chasing.
  - The raw `duration` column is bet-to-payout latency, not betting duration.
  - No demographics.
- **Paper inconsistencies:** e.g. the 0.72 vs 0.78 correlation in Table 5 vs the text, and an unexplained "n = 23,365". Cite counts from the code-reproduced figures.

### Kesaite, Wardle and Rossow (2024) [#8] — systematic review of the Total Consumption Model
Access: full.
- **Labels in the 17 reviewed studies:** all used validated self-report screens:
  - PGSI: 12
  - SOGS: 5
  - DSM/NORC/BBGS: 5
  - "vital few" spend concentration: 1
  - None used clustering, self-exclusion or operator flags.
  - Only three used operator account data (bwin; Forrest & McHale).
- **High spend is not the same as harm:**
  - In Grönroos et al. 2022, 46% of problem gamblers were among the top 4.2% of spenders, and 29% of top spenders were problem gamblers. There is "a correlation but no complete overlap".
  - In Tom et al. 2014, about 80% of online spend came from 5% of gamblers.
- **Risk curves:** categorical consumption measures give J-shaped curves. Continuous measures give linear or r-shaped ones, meaning "a considerable fraction of gambling harm might occur at moderate or intermediate levels".
- **Relevance:** a caveat for spend-only rule thresholds and for using the top 5% wagered as a proxy label.

### Marionneau, Ristolainen and Roukka (2025) [#10] — scoping review of risk-assessment models
Access: full (Helda repository; appendices A and B not read). Covers 31 academic studies and 11 commercial models, 2015–2025.
- **Label sources:**
  - Survey measures such as PGSI: 12 studies.
  - Voluntary self-exclusion: "five" in the text but 4/22 in Table 2.
  - Others: limit changes, daily risk categories, markers of harm, BBGS/RG-tool use.
- **Clustering:** 10/31 studies (k-means, HMM, DTW, etc.). "there are no empirically defined limits to distinguish groups. Thresholds for groups would therefore require evidence-based and theory-driven analysis."
- **Data and cohorts:**
  - All 31 studies aggregated their data.
  - 21 used training windows of 1 to under 12 months.
  - N ranged from under 1,000 to over 150,000.
  - Positive-class prevalence ranged "from 20 % to less than 1 %".
- **Metrics:** most studies used ROC AUC. **Only 3/18 reported PRAUC.**
- **Recommendations:**
  - Self-exclusion is "unlikely to be an optimal measure".
  - PGSI "can be biased".
  - Combine separate time and money measures, with thresholds informed by evidence such as the lower-risk gambling guidelines (Hodgins et al. 2023).
  - Current models find the "one percent" but miss lower-severity risk.
- **Regulator indicators it lists:** UKGC's seven categories; the Dutch KSA, e.g. more than 6 h of gambling in 24 h.
- No crypto-gambling studies are included. This is a gap the project fills.

### Regulatory and grey literature [#1, #4, #5, #6, #11, #12, #13, #17]
None of these labels players. They supply the **markers**, **definitions** and **prevalence anchors** for the rule-based labelling step.

**Advisory Board for Safer Gambling (2021) [#1]** — "Progress Report on the National Strategy to Reduce Gambling Harms – Year Two".
- **Publication:** published 7 July 2021 and last updated 11 May 2022, on the GC site. It is a web page with no page numbers, so cite it by part and section.
- **Identity confirmed** 2026-10-10: all three quotes below are in this report. It is not the 2019 ABSG advice to the GC, which contains #4.
- **Time.** Part "Delivery and governance", §5 "Evaluation of policy", Case study 3 "Evaluation of Safer Games Design":
  > "In the short term, the following metrics will be used to understand impact: the number and proportion of sessions which last more than 60 minutes; the number and proportion of sessions which result in a sizeable loss to the player; changes in staking patterns."
  - No loss amount is given.
  - These are the GC's own metrics for evaluating its online slots design changes (in force October 2021). Footnote 47 credits the GC's evaluation plan (February 2021; see the off-list section below).
  - They measure a policy's effect across all sessions, not harm in an individual player.
- **Money.** Part "Prevention and education", §2 "Improved regulatory protections", sub-section "Customer interaction and affordability", footnote 76:
  > "Our Year One Progress Report recommended operators should be required to publish figures on the number of customers losing more than £500 per month as part of a drive to increase transparency. In the Nordic countries, operators are required to submit losses for the highest 5% of spenders."
  - The £500 is a transparency (league-table) figure, not an intervention trigger. It originates in the Year One report (2020, off-list).
  - The second sentence gives regulatory precedent for a top-5% spend cut.
- **Combining markers.** The same sub-section:
  > "The evidence of high harms associated with high spend is strong, together with factors such as length of gambling sessions, number and type of gambling activities undertaken. Recent research using machine learning has shown that a combination of variables are better predictors than single variables to identify those at risk."
  - The machine-learning claim is credited to footnote 74 (Fiedler et al. 2019, on spending concentration).
  - Footnote 75 (Finkenwirth et al. 2020, machine learning to predict self-exclusion) fits the claim better. The footnotes may be off by one, so check before citing the underlying study.
- **Multiple accounts.** Highly engaged gamblers hold multiple accounts (§2, "Single customer view"), so single-operator data undercounts. The same applies to one Ethereum address.

**Gambling Commission (n.d.) "Detection of harms" [#4]** — about 75% confident of the match. It is a page inside the ABSG advice, hosted on the GC site and last updated 25 March 2021, so it may be better cited as ABSG.
- It criticises self-exclusion as a label: harm affects "a much wider range of players than just those who go on to self-exclude – which is the basis of many operators algorithms."
- "Thresholds and triggers should not be set too high".
- "Gambling late at night is recognised as being associated with harmful gambling."
- No numeric thresholds.

**Gambling Commission (2023) customer interaction guidance [#5]** — formal guidance under SR Code 3.4.3, in effect from 31 Oct 2023.
- Requirement 5 lists seven indicator categories: spend; patterns of spend; time; gambling behaviour; customer-led contact; use of management tools; account indicators. Only the first four can be partly observed from bet data (see the table below).
- **No numeric cutoffs.** It says thresholds should be "realistic, based on average available income", and warns that thresholds "set too high will result in failing to detect some customers".
- **What counts as a "strong" indicator:** "one indicator which itself is a strong indicator", or "a number of less serious indicators might cumulatively amount to a 'strong' indicator". This maps directly onto rule-based cluster labelling.
- Requirement 9 has five escalating action tiers (early to very strong). These could serve as ordinal label levels.
- **Cohort:** monitor "from the point when an account is opened", for "all customer activity". It flags "lower levels of protection for new customers" as a key risk. This argues against excluding low-activity players from monitoring, even if they are excluded from clustering.
- Requirement 14 says interaction rates should be at least the problem-gambling rate for the product (see prevalence below).
- **Not in this source:** the £125 / £500 figures are from the GC Summer 2023 consultation. The final rule is a separate licence condition, SR Code 3.4.4 [#17]: £150 deposits minus withdrawals in a rolling 30 days, from 28 Feb 2025.

**Gambling Commission (2025) "Adverse consequences" [#6]** — medium confidence: most likely "Understanding the adverse consequences of gambling" (2 Oct 2025, GSGB Year 2 data).
- **PGSI bands:** 0; 1–2 low risk; 3–7 moderate risk; 8+ problem gambling.
- **Prevalence:** PGSI 8+ is 2.7% of adults and 4.5% of past-year gamblers. It is around 5× higher among online slots/casino players.
- Consequences are self-reported, so none are observable in this dataset. 2% of PGSI-0 gamblers still reported resource harms, so PGSI alone misses some harm.

**Gambling Commission (2024) LCCP SR Code 3.4.4 "Financial vulnerability check" [#17]**
- **What it is:** a licence condition (Social Responsibility code) for remote licences: "Social Responsibility (SR) Code 3.4.4 is in force from 30 August 2024".
- **Access:** read in full on the GC's LCCP pages on 10 October 2026. The page shows no publication date, so cite the in-force dates.
- **Trigger:** the check is required when "the customer's deposits minus withdrawals exceeds" a set amount "in a rolling 30-day period":
  - **£500** "Between 30 August 2024 and 27 February 2025";
  - **£150** "From 28 February 2025".
- **What the check involves:**
  - At minimum, "a customer-specific public record information check for significant indicators of potential financial vulnerability": a bankruptcy order, CCJ, IVA, HCJ, administration order, DRO or equivalent.
  - Licensees must then "take proportionate action when risk is identified".
  - No new check is needed if one, or a financial risk assessment, was done in the previous 12 months.
- **Status:** a trigger for an affordability check, not a marker of harm. It is the only binding UK money threshold among the sources.
- **Observable here:** these casinos are smart contracts with no player account. Every bet is a transfer from the player's wallet and every payout a transfer back, so deposits minus withdrawals = net loss.
- **Timing:** the rule postdates the data (2018–2020), so it is applied retrospectively, as a benchmark.
- **Use:** £150 is trigger T4 (heavy loss) in `thresholds.md`. £500, the earlier figure, matches T3 (extremely heavy loss).

**OHID (2023) Gambling-related harms evidence review [#11]**
- PGSI 1–2 is low risk, 3–7 moderate risk and 8+ problem gambling. The report groups 1–7 as "at-risk", but the glossary also counts problem gambling as at-risk. The two documents are inconsistent here.
- Prevalence (HSE 2018):
  - problem gambling: 0.5% of the population (0.4% by PGSI alone)
  - elevated risk: 3.8%
  - at-risk share among online slots/casino/bingo participants: 44.2%
- Partly observable from bet data: harmful gamblers are "far more likely to participate in 7 or more gambling activities". The number of distinct games is observable.
- Most other risk factors are demographic or health-related, so they are not observable.

**Playtech Protect (2021) BetBuddy behavioural markers [#12]** — "Behavioural Markers of Harm: Insights from BetBuddy machine learning models", Industry Research Brief Vol 2(1).
- **Label:** self-exclusion "for at least six months" by previously regular players. This is the kind of label that #4 and #10 criticise.
- **Performance:** random forests with "around 40 behavioural features". The brief says "The models perform well with average test set performance of 95%" (p.2), and endnote ii says "The standard metric we use is cross-validation AUROC". The folds, and whether the split is by player or by time, are not stated.
- **Observable top features:**
  - number of different games
  - increase in play frequency
  - frequency of play (previous and recent periods)
  - bets per day
  - trend consistency of frequency
  - session time per day
  - total bet per day
- Deposit features rank highest but are not observable here.
- "measures of trend and variance account for over 40% of model decision-making". Current activity levels alone are insufficient, so use changes and volatility in bet amount.
- Used for the SVM's main features (`src/features/observation.py`, 2026-10-19): frequency of play (days between active days, sessions per day), increase in play frequency, bets per day (also the deposit proxy: each bet is a wallet transaction), trend consistency of frequency (rank correlation of daily bets over days 1–3), number of games, volatility in bet amount. Session time per day was left out: on this data it reproduces T2 (AUC 0.82) and adds nothing to bets per day (r = 0.91).
- The category-importance percentages could not be read reliably from the PDF. Check them against the chart before citing.

**Regan et al. (2022) [#13]** — "Policies and interventions to reduce harmful gambling: an international Delphi consensus and implementation rating study", Lancet Public Health 7(8):e705–e717.
- 35 experts rated 103 measures. No markers, cutoffs or prevalence figures.
- Relevant measures in the final 40:
  - feedback of real-time information on time spent and money lost
  - single customer view
  - an independent data bank
  - minimum speed of play
- "Standardised tracking system to identify customers who gamble harmfully" was rated highly effective (84.4%) but did not make the final 40.
- Useful as policy motivation for the artefact, not for labelling.

#### Markers observable from bet-only data

| Marker | Source(s) | Observable here? |
|---|---|---|
| Spend / total staked, net loss | #5, #1, #8, #17 | Yes. Stakes and net loss; with no player account, net deposits = net loss (#17) |
| Long sessions (>60 min) | #1, #5, #10 (KSA >6 h/24 h) | Yes, once a session gap is defined |
| Frequency of play, active days, bets per day | #5, #12, #14, #3 | Yes |
| Increase or trend in frequency or stakes; bet variability | #5, #12 | Yes |
| Binges / bursts | #5, #3 | Yes |
| Number of different games | #11, #12, #5 | Yes (within/across Etheroll, Dice2Win, FCK) |
| High-risk products / strategy (low win probability, high stakes) | #5, #14 | Yes (`success_probability`) |
| Staking up after a big win | #5 | Partly (bet-payout matching is imperfect, #16) |
| Loss chasing | #5, #2 | Weak (no reliable time ordering, #16) |
| Night-time play | #4, #5, #12 | Not reliable (UTC timestamps, no player location) |
| Deposits, failed deposits, payment methods, limits, contact | #5, #12 | No |

#### Prevalence anchors for the expected positive-class rate

| Figure | Population | Source |
|---|---|---|
| 8.5% problem gambling | Online slots/casino/bingo participants (HSE 2018) | GC Req. 14 page linked from #5 |
| 4.5% PGSI 8+ | Past-year gamblers (GSGB 2024) | #6 |
| 2.7% PGSI 8+ | All adults (GSGB 2024) | #6 |
| 0.5% problem / 3.8% at risk | Whole population (HSE 2018) | #11 |
| 20% to <1% | Positive class across ML studies | #10 |
| Top 5% by wager = 518 players | This dataset (heavy involvement, not harm) | #16 |

### Implications for this project
- **Labelling.** Cluster-derived labels (#14, #3) are chosen by judgement, and #10 says group thresholds lack an empirical basis. Rule-based labelling that uses the #5 "strong indicator" logic (one pronounced marker, or several weaker ones together) addresses that criticism directly. Document every threshold and its source. The chosen thresholds, with their sources and flag rates on this data, are in `thresholds.md`.
- **Spend is not enough.** #8 and #12 both warn against relying on spend levels alone. Combine level, trend and variability features.
- **Cohort.** #3's ≥1-bet cohort produced a "binge" cluster whose median player played one day. #14 required players to be active on days 3–10. With 1,913 one-bet players in this dataset *(own check; median 11 bets)*, a minimum-activity rule for clustering is justified. Under #5, those players should still be scored rather than ignored.
- **Positive rate.** The plausible band is about 4–9% (#6, #5). The top-5% split from #16 lands in that band, but it measures involvement, not harm (#8).
- **Metric.** PRAUC is used in only 3/18 studies (#10), which supports it as a contribution.
- **Data cleaning.** Decide what to do with the 31,120 FCK rows that have an empty `game_type`, and record the address-level vs transaction-level FCK removal divergence from #16's text.

## Related papers read but not on the approved list

Not part of the 16 approved sources, so they should not be cited without checking with the supervisor. They are recorded here for context only.

- **Auer and Griffiths (2022/23)**, "Operationalize Chasing Losses", 10.1007/s10899-022-10144-4. Risk groups come from the operator's "mentor" tool risk score. k-means is descriptive only: two significant chasing metrics, four clusters (elbow method). Cohort: all 16,771 players who wagered at least once in Dec 2021. Full text read.
  - Full citation: Auer, M. and Griffiths, M.D. (2023) 'An empirical attempt to operationalize chasing losses in gambling utilizing account-based player tracking data', *Journal of Gambling Studies*, 39(4), pp. 1547–1561 (open access, PMC10628006).
  - Five metrics (sessions = gaps of 15 min or less): (1) within-session chasing, the per-session Spearman correlation of wager amount with wager order (sessions with ≥ 3 wagers), averaged per player; (2) across-session chasing, Spearman of a session's result (won − wagered) with the next session's amount wagered, pairs within 24 h; (3) the same across consecutive days; (4) % of sessions ending with a balance under €5; (5) % of sessions with more than one deposit.
  - Only (5) separated the operator's risk groups in both Kruskal-Wallis tests and the multinomial regression. The Spearman metrics barely did, and (3)'s Results and Discussion disagree.
  - Used in `src/features/observation.py` (2026-10-19): metric 1 as published; metric 2 moved to bet level (return vs log change to the next stake, to avoid a stake-persistence confound); 3–5 dropped (3 needs more than three days; 4–5 need balances and deposits).
  - This is not the same paper as approved #3 (Auer and Griffiths 2024, 10.1080/16066359.2023.2264763).
- **Edson et al. (2025)**, "Multidimensional Loss Chasing", 10.1007/s10899-025-10391-1. No unsupervised learning. It uses ROC-optimised thresholds, with voluntary self-exclusion data. Cohorts: 36,331 sports bettors and 34,594 DFS players. Abstract and authors' summary only; full text was paywalled.
- **Advisory Board for Safer Gambling (2020)**, "Progress Report on the National Strategy to Reduce Gambling Harms" (Year One), published 26 June 2020 on the GC site. Full text read (print view).
  - This is where #1's £500 figure comes from. Under "Possible metrics" → "Affordability checks", it proposes requiring operators to publish "the percentage of gamblers with cumulative losses of more than £500 per month".
  - It also proposes publishing "the number of customers to lose £100 or more in a day".
- **Gambling Commission (2021)**, "Online games design and reverse withdrawals: evaluation of changes to slots games", last updated 29 January 2021. Full text read.
  - This is the original wording of #1's time metric. It lists, as short-term headline metrics: "The number and proportion of sessions which last >60 minutes".
  - Change in PGSI is the longer-term outcome.
- **Gambling Commission (2023)**, "Assessment of online games design changes", section "Session length", last updated 8 June 2023. Full text read.
  - Across "over 430 million sessions" of online slots, "the proportion of sessions lasting over 60 minutes reduced from 7.8 percent in the six months prior to the changes to 6.9 percent in the six months post-changes".
  - This is a UK benchmark for T1 (see `thresholds.md`).
- **"Professionals' Perspectives on Advanced Technologies in Responsible Gambling" (2026)**, 10.1007/s10899-026-10525-z. Qualitative interview study (four themes). No player data, no clustering, so not relevant to labelling. Abstract only. The DOI may have been supplied by mistake.
