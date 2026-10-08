# Approved reference list

16 sources, UWE Harvard. Matches the Assessment 1 approved list.

| # | Authors | Year | DOI / note |
|---|---|---|---|
| 1 | Advisory Board for Safer Gambling | 2021 | Regulatory context |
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

## Baselines for the PRAUC target band (0.55–0.75)

- **Sándor and Bakó (2024)** — PRAUC 0.58–0.74 (cluster-derived labels, crypto data). [#14]
- **Jiao, Wong-Padoongpatt and Yang (2024)** — PRAUC ~0.53–0.74 (SVM, behavioural markers). [#7]
- **Andersson et al. (2025)** — ROC AUC ~0.61, F1 0.76–0.81 (XGBoost, operator-labelled data). [#2]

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
- **Model:** trimmed k-means (1% trim). k chosen by Silhouette and Dunn indices.
- **Code and data:** github.com/sampaat/problem_gambler_prediction (R) and Zenodo 10.5281/zenodo.5600259. The code disagrees with the paper's text in several places, and the code is what produces the published tables:
  - "day" means the k-th distinct UTC date with a bet, not calendar days;
  - cohort entry requires a first bet on days 1–10 of the sample (the text says 12);
  - players need more than 2 bets in the sample;
  - each player's last bet is dropped;
  - features are z-scored before `trimkmeans(k=2, trim=.01, runs=100)`.
- **Replication:** `src/features/sandor_bako.py` reproduces Tables 1 and 3 exactly on the authors' data (`python -m src.features.validate_sandor_bako`).
- **Clusters:** two in every sample (casual: ~6–9 games over 1–2 active days; intensive: ~62–303 games over ~6 active days).
- **Contrast with this project:** they use k-means with k=2. This project uses DBSCAN, then rule-based labelling, then a classifier.

### Andersson et al. (2025) [#2] — operator labels (supervised)
- **Unsupervised labelling:** no. Labels come from the operator's manual responsible-gambling risk assessments.
- **Clustering role:** hierarchical clustering (complete linkage, Euclidean) was run post hoc on SHAP values of preliminary models. It only confirmed a two-group structure that justified a binary target.
- **Cohort:** flagged/at-risk players only (n=35,048), not a random sample. The authors state this as a limitation.
- **Model and features:** XGBoost, 25 engineered features (e.g. weekly loss-chasing, net-balance trend, max deposit, session sums, daily total bets).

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

### Regulatory and grey literature [#1, #4, #5, #6, #11, #12, #13]
None of these labels players. They supply the **markers**, **definitions** and **prevalence anchors** for the rule-based labelling step.

**Advisory Board for Safer Gambling (2021) [#1]** — which document this is remains uncertain.
- Most likely "ABSG Progress Report on the National Strategy to Reduce Gambling Harms – Year Two" (7 July 2021). The other candidate is the 2019 advice to the GC, which was republished on 17 May 2021 and contains "Detection of harms" (#4).
- The GC's evaluation metrics include "the number and proportion of sessions which last more than 60 minutes", sessions with "a sizeable loss" (no amount given) and "changes in staking patterns".
- "a combination of variables are better predictors than single variables" (spend, session length, number and type of activities).
- It cites a recommendation that operators publish the number of customers "losing more than £500 per month".
- Highly engaged gamblers hold multiple accounts, so single-operator data undercounts. The same applies to one Ethereum address.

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
- **Not in this source:** the £125 / £500 figures are from the GC Summer 2023 consultation. The final rule is £150 *net deposits* in 30 days, from Feb 2025. That source is not on the approved list, and the measure needs deposit data this dataset lacks.

**Gambling Commission (2025) "Adverse consequences" [#6]** — medium confidence: most likely "Understanding the adverse consequences of gambling" (2 Oct 2025, GSGB Year 2 data).
- **PGSI bands:** 0; 1–2 low risk; 3–7 moderate risk; 8+ problem gambling.
- **Prevalence:** PGSI 8+ is 2.7% of adults and 4.5% of past-year gamblers. It is around 5× higher among online slots/casino players.
- Consequences are self-reported, so none are observable in this dataset. 2% of PGSI-0 gamblers still reported resource harms, so PGSI alone misses some harm.

**OHID (2023) Gambling-related harms evidence review [#11]**
- PGSI 1–2 is low risk, 3–7 moderate risk and 8+ problem gambling. The report groups 1–7 as "at-risk", but the glossary also counts problem gambling as at-risk. The two documents are inconsistent here.
- Prevalence (HSE 2018):
  - problem gambling: 0.5% of the population (0.4% by PGSI alone)
  - elevated risk: 3.8%
  - at-risk share among online slots/casino/bingo participants: 44.2%
- Partly observable from bet data: harmful gamblers are "far more likely to participate in 7 or more gambling activities". The number of distinct games is observable.
- Most other risk factors are demographic or health-related, so they are not observable.

**Playtech Protect (2021) BetBuddy behavioural markers [#12]** — "Behavioural Markers of Harm: Insights from BetBuddy machine learning models", Industry Research Brief Vol 2(1).
- **Label:** self-exclusion "for at least six months" by previously regular players. Random forests with about 40 features reach a cross-validated AUROC of 95%. This is the kind of label that #4 and #10 criticise.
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
| Spend / total staked, net loss | #5, #1, #8 | Yes (stakes, not deposits) |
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
- **Labelling.** Cluster-derived labels (#14, #3) are chosen by judgement, and #10 says group thresholds lack an empirical basis. Rule-based labelling that uses the #5 "strong indicator" logic (one pronounced marker, or several weaker ones together) addresses that criticism directly. Document every threshold and its source.
- **Spend is not enough.** #8 and #12 both warn against relying on spend levels alone. Combine level, trend and variability features.
- **Cohort.** #3's ≥1-bet cohort produced a "binge" cluster whose median player played one day. #14 required players to be active on days 3–10. With 1,913 one-bet players in this dataset *(own check; median 11 bets)*, a minimum-activity rule for clustering is justified. Under #5, those players should still be scored rather than ignored.
- **Positive rate.** The plausible band is about 4–9% (#6, #5). The top-5% split from #16 lands in that band, but it measures involvement, not harm (#8).
- **Metric.** PRAUC is used in only 3/18 studies (#10), which supports it as a contribution.
- **Data cleaning.** Decide what to do with the 31,120 FCK rows that have an empty `game_type`, and record the address-level vs transaction-level FCK removal divergence from #16's text.

## Related papers read but not on the approved list

Not part of the 16 approved sources, so they should not be cited without checking with the supervisor. They are recorded here for context only.

- **Auer and Griffiths (2022/23)**, "Operationalize Chasing Losses", 10.1007/s10899-022-10144-4. Risk groups come from the operator's "mentor" tool risk score. k-means is descriptive only: two significant chasing metrics, four clusters (elbow method). Cohort: all 16,771 players who wagered at least once in Dec 2021. Full text read.
  - This is not the same paper as approved #3 (Auer and Griffiths 2024, 10.1080/16066359.2023.2264763).
- **Edson et al. (2025)**, "Multidimensional Loss Chasing", 10.1007/s10899-025-10391-1. No unsupervised learning. It uses ROC-optimised thresholds, with voluntary self-exclusion data. Cohorts: 36,331 sports bettors and 34,594 DFS players. Abstract and authors' summary only; full text was paywalled.
- **"Professionals' Perspectives on Advanced Technologies in Responsible Gambling" (2026)**, 10.1007/s10899-026-10525-z. Qualitative interview study (four themes). No player data, no clustering, so not relevant to labelling. Abstract only. The DOI may have been supplied by mistake.
