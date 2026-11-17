# Labelling thresholds

The static thresholds for the rule-based labelling step (Objective 1): what each one is, where it comes from, how it is measured on bet-only data, and how many players it flags here. The four triggers follow the "Rule-based labelling" cell in `notebooks/project_diary.ipynb`. Values live in `config/regulatory_thresholds.yaml`. Reference numbers [#n] follow `references.md`.

Written 2026-10-09; updated 2026-10-10 to the diary's five triggers, and 2026-11-16 when T5 (top 5% wagered) was dropped as a trigger, leaving four, and 2026-11-17 when the session gap moved from 60 to 15 minutes (`notebooks/02_risk_labels.ipynb`, section 6). Figures marked *(own check)* are over each player's whole history. They come from the whole-history check `python -m src.labelling.markers` at commit `a829893` (removed when the pipeline was streamlined, since the label is now computed on the outcome window only, §4.1); `notebooks/02_risk_labels.ipynb` recomputes the four triggers on the same data and checks them against `src/labelling/markers.py`. The run uses:
- `data/interim/clean_bets.parquet` (10,357 players, 1,743,478 bets);
- sessions split after 15 min without a bet (`config/features.yaml`; #14 uses 60, and figures at 60 min are marked as such);
- money converted to GBP at each bet's daily rate (section 3).

These figures are not stated in any source.

## 1. Why so few numbers

The approved sources contain very few hard numeric cutoffs, and that scarcity is itself a finding:

- **#5 (GC 2023)** sets no numeric cutoffs. Thresholds should be "realistic, based on average available income", and thresholds "set too high will result in failing to detect some customers".
- **#4 (GC, Detection of harms)** gives no numbers. It only says "Thresholds and triggers should not be set too high".
- **#10 (Marionneau et al. 2025)**: "there are no empirically defined limits to distinguish groups. Thresholds for groups would therefore require evidence-based and theory-driven analysis."
- **#17 (GC SR 3.4.4) is the exception.** It sets a binding £150 limit on deposits minus withdrawals per rolling 30 days. But that figure triggers an affordability check; it does not label anyone as harmed.

None of the triggers below "identifies a problem gambler". They mark **elevated risk or harm**. The only diagnostic cutoff in the sources is PGSI 8+ [#6, #11], which is a questionnaire score and cannot be observed in this data. #5's position is that markers are combined: "one indicator which itself is a strong indicator", or "a number of less serious indicators might cumulatively amount to a 'strong' indicator".

## 2. The triggers

| # | Trigger | Value | Source | What it measures | Players flagged *(own check)* |
|---|---|---|---|---|---|
| T1 | Long session | > 60 min | #1 | Time | 2,376 (22.9%) with at least one |
| T2 | Long time spent gambling | > 6 h in 24 h | Dutch KSA, via #10 | Time | 610 (5.9%) |
| T3 | Extremely heavy loss | ≥ £500 net loss in 30 days | #1; also #17 until Feb 2025 | Money | 1,822 (17.6%) |
| T4 | Heavy loss | ≥ £150 net loss in 30 days | #17 | Money | 3,007 (29.0%) |

- T3 and T4 are the same measure at two levels, so **every T3 player is also a T4 player**. 1,185 players are T4 only.
- Expected positive rate: **about 4–9%** of players (section 5). Only T2 lands inside it on its own (5.9%); every other trigger overshoots it.
- A further candidate from the sources, seven or more gambling activities (#11), does not transfer to this data and is not a trigger (see "Not used" below).
- An involvement measure, the top 5% by total wagered (#16, after LaBrie et al. 2008; 518 players, 5.0%), was considered and **dropped as a trigger**: it marks heavy involvement, not harm (#8), and is not a published risk threshold (see "Not used" below).

### T1 — Long session: longer than 60 minutes
- **Source.** #1 (ABSG Year Two report, §5 "Evaluation of policy", Case study 3) lists the GC's short-term metrics for evaluating its online slots design changes. The first is "the number and proportion of sessions which last more than 60 minutes".
  - #1 credits the wording to the GC's own evaluation plan (February 2021; off the approved list).
  - #5 names *time* as one of its seven indicator categories but gives no number.
- **Status.** This is a **population-level metric for evaluating a policy**, not a per-player trigger. Nothing in #1 says one 61-minute session indicates harm.
- **Measured here.** A session ends after more than 15 min without a bet (#14 uses 60; the choice is in `notebooks/02_risk_labels.ipynb`, section 6). Its length runs from its first bet to its last, so a one-bet session has length 0 and real play time is understated.
- **On this data.**
  - 9.2% of the 142,767 sessions last over 60 min. The median session is 7.5 min (14.7 min among sessions with more than one bet). At the 60-min gap: 28.3% of 80,872 sessions, median 19.7 min.
  - 22.9% of all players and **32.0% of cohort players** (≥ 3 bets in the 21-day sample; `config/model_params.yaml`) have at least one such session (35.4% and 49.2% at the 60-min gap).
  - Stricter per-player forms: 1,343 players (13.0%) have two or more, and 467 (4.5%) have them in at least half of their sessions.
  - **UK benchmark (off-list).** The GC's 2023 assessment of its slots design changes reports 7.8% of online slots sessions over 60 min before the changes and 6.9% after, across over 430 million sessions. Here the figure is 9.2% at the 15-min gap, close to the GC's (28.3% at the 60-min gap, about four times higher).
    - Operators count log-in sessions, not the inactivity gap used here, so treat this as indicative.
    - It is still consistent with this being a heavily involved population.
- **Use.** A weaker trigger, or a descriptive feature for the clusters. It is too common in this population to be a strong trigger on its own.

### T2 — Long time spent gambling: more than 6 hours in 24 hours
- **Source.** The Dutch regulator (KSA) indicator, as listed in #10. It is the only hard *daily* time limit in the sources.
- **Measured here.** Active time in a player-relative day (24 h from the first bet, `features.yaml`) is the sum of gaps between consecutive bets in the same session. Each gap counts toward the day of the earlier bet.
  - This is betting activity time, not time logged in.
  - Gaps of up to 15 min count as play, which can overstate it; a one-bet session counts as 0, which understates it.
- **On this data.** 610 players (5.9%; 8.3% of cohort players).
  - Stricter reading: a single session longer than 6 h flags 140 players (1.4%).
  - Wider gaps count more pauses as play: 865 players (8.4%) at 30 min and 1,151 (11.1%) at 60.
- **Use.** The time half of the combined rule (section 4).

### T3 and T4 — Extremely heavy and heavy loss: £500 and £150 in 30 days
- **T3 source (£500).** #1 (ABSG Year Two report, §2 "Improved regulatory protections", "Customer interaction and affordability", footnote 76) recalls ABSG's recommendation that operators publish "the number of customers losing more than £500 per month".
  - The recommendation comes from ABSG's Year One report (2020; off the approved list). There it is a league-table transparency measure: "the percentage of gamblers with cumulative losses of more than £500 per month".
  - It is a **reporting figure**, not an intervention trigger, so describe it as a regulator-referenced level of heavy loss.
  - £500 was also #17's trigger from 30 Aug 2024 to 27 Feb 2025.
- **T4 source (£150).** #17, licence condition SR 3.4.4, requires a financial vulnerability check when "the customer's deposits minus withdrawals exceeds" **£150** in a rolling 30 days, from 28 Feb 2025.
  - This is the trigger for an affordability check, not a harm marker. It also postdates the data.
  - It is the only binding UK money threshold among the sources.
- **Why net deposits are observable here.** Each player is an Ethereum wallet address, and the casinos are smart contracts that keep no player account or balance:
  - every bet is a transfer from the player's wallet to the contract;
  - every payout is a transfer back.
  - So, unlike in #5's account-based setting, *deposits minus withdrawals = stakes minus payouts = net loss*, and #17's figures apply directly.
- **Measured here.** Net loss = stakes − payouts, in GBP at each bet's daily rate (section 3).
  - "In 30 days" is read as **any rolling 30 days**, #17's own window. It is also the strictest reading of #1's "per month".
  - "Or more" (≥), as in the diary. The sources say "more than" and "exceeds" (>); with continuous GBP values the counts are identical.
- **On this data.**

  | Net loss (≥) | Rolling 30 days | Calendar month |
  |---|---|---|
  | £150 (T4) | 3,007 (29.0%) | 2,337 (22.6%) |
  | £500 (T3) | 1,822 (17.6%) | 1,430 (13.8%) |
  | £1,000 (sensitivity only) | 1,284 (12.4%) | 1,034 (10.0%) |

  Total net loss across all players is £4.12m.
- **Caveats.**
  - **#8: spend is not harm.** Loss alone over-flags well-off players and misses harm at moderate spend.
  - **Inflation.** The £ figures are 2021–2025 money applied to 2018–2020 losses, and they are not deflated. This makes the thresholds slightly stricter than intended.
- **Use.** The money half of the combined rule (section 4).

### Not used — Top 5% gamblers by total wagered
- **Source.** #16 groups "heavily involved" bettors as the top 5% by total wagered, following LaBrie et al. (2008).
  - #1 (footnote 76) adds regulatory precedent: "In the Nordic countries, operators are required to submit losses for the highest 5% of spenders."
- **Measured here.**
  - The authors' code uses `np.percentile(total_wagered, 95)` with a strict `>`. That gives **389.41 ETH** and **518 players**, reproduced exactly.
  - Measured in GBP, the 95th percentile of total wagered is about £54,500.
- **Why it does not transfer.** Involvement, not harm. In Grönroos et al. (2022), cited in #8, 46% of problem gamblers were among the top 4.2% of spenders, and 29% of top spenders were problem gamblers: "a correlation but no complete overlap". It is also not a published *risk* threshold: it is a percentile that sets its own rate, so it lands in the expected band by construction, not by measuring harm.
- **Use.** Not a trigger (dropped 16 November 2026, when the thresholds were aligned to the two indicator categories with published numeric cutoffs: time and spend). Total wagered stays available as a descriptive quantity, but no rule or label depends on it.

### Not used — Seven or more gambling activities
- **Source.** #11: harmful gamblers are "far more likely to participate in 7 or more gambling activities".
- **Why it does not transfer.**
  - In #11, "activities" are gambling *types* (lottery, scratchcards, sports betting, slots, …).
  - Every bet in this data is the same type: online casino dice, coin-flip or roll games.
  - The data has 9 provider × game combinations. Only 15 players use 7 or more, and that counts games, not activity types.
- **Use.** Not a trigger. Record it, with this reason, as a marker that does not transfer. The number of distinct games stays a feature, because #12 lists "number of different games".

## 3. Money in GBP: ETH→GBP conversion

Every amount in the data is in ETH. ETH/GBP moved between **£66 and £316** over the data period (Dec 2018 low, Aug 2018 high), so a single conversion rate would be wrong. (The often-quoted $1,400 peak was January 2018, before this data starts.)

**Method** (`src/data/eth_gbp.py`). Each bet is converted at the rate for its own UTC day:

```
eth_gbp(D) = mean ETH/USD over UTC day D  ÷  USD per GBP on D
```

- **ETH/USD:** the mean of the 24 hourly closing prices on Coinbase's ETH-USD market (public candles API).
  - This is a time-weighted daily average, because bets happen at any time of day.
  - Every day has at least 22 of 24 hourly candles; only 2 days are short.
- **USD per GBP:** Bank of England series XUDLUSS (spot rate, 4 pm London).
  - Weekends and bank holidays carry the last earlier fixing, for at most 4 days.
- **Why two legs:** ETH-USD was the deepest fiat market for ETH at the time, and the GBP leg comes from the UK's official source. Coinbase's direct ETH-GBP market opened only in Sep 2018 and was thinner.

**Validation** *(own check)*:
- **Against the direct market.** Coinbase ETH-GBP agrees with the derived rate over the 555 days where both exist (from 2018-09-07): the median absolute difference is **0.30%**, the 95th percentile 1.9%, and the maximum 5.4%.
- **Daily against a single rate.** Converting at a single mean rate (£147/ETH) instead of the daily rate puts players on the other side of the line:

  | Rate used instead of the daily one | T3 (£500) | T4 (£150) |
  |---|---|---|
  | Period mean, £147/ETH | 218 players | 279 players |
  | Period low, £66/ETH | 551 | 810 |
  | Period high, £316/ETH | 741 | 1,120 |

**How to use it:**
- `python -m src.data.eth_gbp --check` writes `data/external/eth_gbp_daily.csv` and runs the cross-check.
- `add_gbp` in `src/data/eth_gbp.py` adds `eth_gbp`, `bet_size_gbp`, `payout_size_gbp` and `net_loss_gbp`; `notebooks/00_preprocessing.ipynb` writes them to `data/interim/clean_bets_gbp.parquet`.
- The features themselves stay in ETH.

## 4. Combining the triggers

*This comparison was made on whole histories (2026-10-09/10), at the 60-min session gap. The same rules at the 15-min gap are at the end of this section. The rule in use is in §4.1.*

Proposed rule, following #5: a confident positive is **one strong trigger** (T2 or T3) **or several weaker ones together**.

Rules of that shape overshoot here: a single strong trigger (T3 or T2) alone flags far more than the band, because in this highly involved crypto population the "strong" triggers are not rare, so neither can stand alone.

Alternatives *(own check)*, all built from the time and money triggers. Rules that could count both T3 and T4 use T3 only, because T4 contains T3 and counting both would count money twice.

| Confident-positive rule | All players (10,357) | Cohort players, ≥ 3 bets in the 21-day sample (6,811) |
|---|---|---|
| T3 and T1 | 1,323 (12.8%) | 1,199 (17.6%) |
| T4 and T2 (£150 and time) | 823 (7.9%) | 745 (10.9%) |
| **T3 and T2 (£500 and time)** | **582 (5.6%)** | **525 (7.7%)** |
| (T4 and T2) or (T3 and T1) — added 2026-10-19, see §4.1 | 1,564 (15.1%) | 1,419 (20.8%) |

**Recommendation: T3 and T2 — extremely heavy loss *and* long time spent gambling.**
- It falls inside the expected band.
- It is what #10 recommends: "combine separate time and money measures".
  - #1 makes the same point (§2, "Customer interaction and affordability"): "a combination of variables are better predictors than single variables".
  - Its footnote for this claim may be misnumbered (see `references.md`).
- It is #5's "several less serious indicators cumulatively" logic, built only from regulator-anchored numbers.
- **It is stable across the money threshold.** Swapping the money trigger gives:

  | Money trigger, with T2 | Players flagged |
  |---|---|
  | T4, £150 | 823 (7.9%) |
  | T3, £500 | 582 (5.6%) |
  | £1,000 (sensitivity only) | 434 (4.2%) |

  All three stay in the band, so report them as a sensitivity analysis.
- **The alternative is T4 and T2.** It uses the only binding UK money threshold (#17), at the cost of a rate near the top of the band. Choose between the two in step 3.

**At the 15-min gap** (2026-11-17, `notebooks/02_risk_labels.ipynb` section 6), whole histories:

| Rule | All players (10,357) | Cohort players (6,811) |
|---|---|---|
| T3 and T1 | 1,043 (10.1%) | 13.8% |
| T4 and T2 | 477 (4.6%) | 6.4% |
| T3 and T2 | 353 (3.4%) | 4.7% |
| (T4 and T2) or (T3 and T1) | 1,167 (11.3%) | 15.5% |

Every T2 player at this gap also has a session over 60 min, so T2 is a stricter form of T1.

### 4.1 The rule chosen for the SVM (2026-10-19)

The split (`notebooks/03_train_test_split.ipynb`) labels each player on their outcome
window only (at most 7 active days), so the rates there are lower than the whole-history
rates in the table above. On the training cohort, at the 15-min gap (2026-11-17):

| Rule | Training cohort | Training stayers | Training / test positives |
|---|---|---|---|
| T3 and T1 | 4.1% | 17.5% | 225 / 57 |
| T4 and T2 | 1.9% | 7.9% | 101 / 26 |
| **(T4 and T2) or (T3 and T1)** | **4.6%** | **19.4%** | **249 / 63** |

At the 60-min gap (2026-10-19) the rule flagged 6.4% of the training cohort and 27.2% of training stayers (349 / 88 positives).

**Chosen: (T4 and T2) or (T3 and T1).**
- Each half pairs a strong marker with a weaker one from the other dimension: the
  extremely heavy loss (£500, T3) with a long session (T1), and the heavy loss (£150, T4,
  the SR Code 3.4.4 figure [#17]) with a long day (over 6 hours, T2). This is #5's "a
  number of less serious indicators might cumulatively amount to a 'strong' indicator",
  and #10's advice to combine time and money.
- It falls inside the 4–9% band on the training cohort (4.6%). It was kept at the 15-min gap as the more conservative choice: on whole histories it flags 11.3%, above the band, where T4 and T2 alone would flag 4.6%, so it misses fewer players at risk at the cost of more false positives.
- It extends T3 and T1 by 24 training stayers who lost £150 or more and played over 6
  hours in a day without reaching £500 (55 at the 60-min gap).
- It uses only the fixed thresholds T1–T4, so it is fully set before the split, and the
  stratification balances it (4.57% train, 4.63% test).
- It is `markers.RULE` in `src/labelling/markers.py`, the only rule the code implements.

## 5. Prevalence check

A labelling rule should flag roughly **4–9%** of players:
- 4.5% PGSI 8+ among past-year gamblers [#6];
- 8.5% problem gambling among online slots/casino/bingo players (GC Req. 14 page linked from #5).

#10 reports positive rates "from 20 % to less than 1 %" across ML studies. If a rule flags 25%, it is too loose; if it flags 0.5%, it is too tight.

Two notes:
- **The denominator matters.** The band is for all gamblers, so compare against all 10,357 players. Inside the project's cohort (≥ 3 bets in the 21-day sample, 6,811 players) the whole-history rates are higher: 4.7% for T3 and T2, 15.5% for the rule in use (7.7% and 20.8% at the 60-min gap).
- **The band is UK-based.** Crypto-casino players are a more involved population, so a rate near the top of the band is defensible. 23% is not.

## 6. Keeping the thresholds out of the SVM

These are **level** triggers. They build the label. So that the model cannot simply restate its label (Objective 3), `src/features/observation.py`:

- **leaves out the quantities the triggers measure:**
  - stake size and net loss (T3, T4);
  - session length (T1) and session time per day (T2);
  - and the number of active days and total bets, which mark negatives only known after the 21-day sample.
- **keeps behaviour the triggers do not encode:**
  - frequency (bets and sessions per active day, days between active days, increase in play frequency);
  - the trend of daily bets;
  - in-session pace, stake volatility and the number of games;
  - two chasing metrics (Auer and Griffiths, 2023).

  That is where the model's added value lies (#12: trend and variance carry "over 40%" of model decisions).

## 7. Open points

- **Session gap (resolved 2026-11-17).** The project now uses 15 min instead of #14's 60 (`notebooks/02_risk_labels.ipynb`, section 6). At 60 min, T1 flags 3,668 players (35.4%) and T2 1,151 (11.1%).
- **Automated play.** Some of the 140 players with a single session over 6 h may be scripts rather than people. Check their bet timing regularity before labelling them.

## Data sources for the conversion

Not literature, so they are not on the approved list, but cite them in the methodology as data sources:

- Bank of England (2026) *Spot exchange rate, US$ into Sterling (XUDLUSS)*. Bank of England Database. Available from: https://www.bankofengland.co.uk/boeapps/database/ [accessed 9 October 2026].
- Coinbase (2026) *Exchange REST API: product candles, ETH-USD and ETH-GBP*. Available from: https://api.exchange.coinbase.com/ [accessed 9 October 2026].
