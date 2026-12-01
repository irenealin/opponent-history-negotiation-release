# Findings — When opponent history helps

An offer is valuable to the negotiating agent only if the opponent accepts it. We ask whether records about this particular opponent help the agent choose a more profitable offer, when changed behavior makes those records misleading, and whether updating during negotiation recovers the lost payoff.

The main contribution is a controlled comparison of **offer-only agents interacting with simulators**. Held-out human decisions provide an exploratory check on acceptance prediction. The study uses structured allocations, item priorities, and numeric context. It includes no LLMs, message interpretation, or new human studies.

## H1 — The human data do not establish an improvement

On the frozen test, personalized minus pooled mean log loss was **−0.034 nats per decision** (95% paired interval **−0.120 to +0.031**). The point estimate favors personalization. The interval leaves room for either an improvement or a worsening. The test retains **99 decisions from 66 responders**, including **24 rejections**. The bootstrap kept repeated responders and shared games together. [Original prediction results](human_prediction.csv)

A local power sensitivity analysis used a 0.05-nat reduction as a planning assumption. It simulated the actual participant and game membership with variability estimated from validation. The eligible validation cohort had 83 decisions from 61 responders, including 10 rejections, so the rejection-loss variability is uncertain. A positive result counted as detected if it passed a two-sided, 5% cluster-robust t test. Estimated power at 0.05 was about 15% under the central assumptions and 10–20% across the checked conditions. This calculation probes the design. The reported human interval uses the frozen paired bootstrap.

A five-fold coverage check inside predictor training gave 290 eligible out-of-fold decisions, including 63 rejections. Estimated power was 27% under the same central assumptions, conditional on the query layout and ignoring dependence from overlapping fit sets. This was a coverage and sensitivity check. An out-of-fold predictive comparison has yet to be run. Simulator-training games stay separate.

## H2 — Accurate history can help. Mismatch can hurt.

Each contrast compares paired episodes with the same opponent and random draws. Payoffs are agent points per episode, with failures scored as zero. The highlighted examples use five reference decisions. The full comparison below shows the three primary contrasts across all history sizes, offer budgets, and opponent conditions. All simulation intervals are **pointwise 95% scenario-bootstrap intervals**, without adjustment across conditions.

[![Full paired payoff comparison across history sizes, offer budgets, and opponent rules](history_contrasts.svg)](history_contrasts.svg)

| Controlled logistic condition | History effect among fixed agents | History effect among adaptive agents |
| --- | ---: | ---: |
| Accurate history, 3 offers | +0.29 [−0.24, +0.78] | **+0.90 [+0.41, +1.34]** |
| Opponent becomes harder, 1 offer | **−1.02 [−1.56, −0.50]** | **−1.02 [−1.56, −0.50]** |
| Opponent becomes harder, 3 offers | **−0.63 [−1.09, −0.17]** | **+0.68 [+0.25, +1.08]** |
| Opponent becomes easier, 3 offers | **+0.63 [+0.10, +1.16]** | **+0.91 [+0.38, +1.42]** |

History was valuable in some matched conditions, and the direction of mismatch mattered. Harder opponents could punish an overly optimistic starting belief. An easier shift could still leave a payoff advantage. Short histories did not always catch up, even with five offers. [Full paired contrasts](history_contrasts.csv)

## H3 — Updating can recover the loss, depending on the opponent

With five reference decisions and a harder opponent, at three offers, personalized-adaptive exceeded personalized-fixed by **1.06 points per episode** (pointwise 95% interval **+0.76 to +1.38**). This supports a benefit from online updating within this controlled simulation.

**Three offers was the smallest tested budget with a positive, interval-supported advantage** over both personalized-fixed and population-adaptive in this condition. The tested budgets were 1, 3, and 5. The comparison is across complete episodes at those budgets. The exact recovery threshold and the round when recovery occurred remain unknown.

| Offer budget | Personalized-adaptive − population-adaptive | Personalized-adaptive − personalized-fixed | Population-adaptive − population-fixed |
| --- | ---: | ---: | ---: |
| 1 | −1.02 [−1.56, −0.50] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| 3 | +0.68 [+0.25, +1.08] | +1.06 [+0.76, +1.38] | −0.25 [−0.52, +0.01] |
| 5 | +1.56 [+1.17, +1.91] | +0.38 [+0.08, +0.70] | −1.42 [−1.61, −1.21] |

At three offers, the updating gain was **1.31 points larger** with history than without it (pointwise 95% interval **+0.94 to +1.70**). That comparison accounts for the effect of updating from the population prior. The five-offer history advantage was larger even though updating added fewer points to the personalized agent than it did at three offers. The population-adaptive comparator also lost ground relative to its fixed counterpart.

The [catch-up table](history_catch_up.csv) lists the first nonnegative estimate across budgets 1, 3, and 5 for every positive history size and shift. An interval that includes zero leaves the ordering uncertain. For example, under the harder shift, one response first catches up in the point estimate at five offers, while three responses first catch up at three offers. Both comparisons have intervals spanning zero. Where all estimates remained negative, the table records **no catch-up within the tested budgets**.

## Robustness depends on the response rule

The noisy threshold simulator already uses a **step response**. Acceptance is 10% below the cutoff and 90% at or above it. The uniform draw chooses a binary response at one of those two probabilities. This is distinct from adding continuous logistic noise to payoff and applying a cutoff. The simulator stayed unchanged.

With five references under this stable threshold, the adaptive history effect was **+4.86 points** at one offer [**+3.61, +6.13**] and **−0.004** at three offers [**−0.54, +0.52**]. At three offers, updating without history gained **+2.43** [**+1.73, +3.28**]. This family supports a check of history and offer budget under a different response curve. Its cutoff was held stable, so it provides no evidence about recovery from a changed threshold.

In the human-trained pooled simulator, personalized-adaptive had **no catch-up within the tested budgets** at any positive history size. With five references and three offers its gap was **−3.00 points** [**−3.54, −2.44**]. That response model uses a common acceptance rule, while the agent receives real individual histories. These are simulator findings about using histories against a pooled rule, separate from H1.

## Checks and revision record

- The [frozen design](DESIGN.md) specified the human split, simulation grid, response seeds, metrics, and bootstrap. The original tables and plots are preserved. The paired contrasts and catch-up rule are follow-ups motivated by feedback after that run. Their 95% intervals are pointwise. Treat cross-cell patterns as descriptive.
- At zero history, paired scenario outcomes agree exactly for population and personalized agents with the same updating setting. At one offer, fixed and adaptive agents agree for the same starting belief. Separate runner tests verify offer choices as well as outcomes.
- Only the simulator applies the current true offset or shift when generating a response. The agent uses observable features and response labels. The test perturbs the simulator offset while holding agent inputs fixed and checks that the first offer and predicted acceptance agree. Every actual reference row belongs to predictor training and therefore comes from a different game than its evaluated validation or test query.
- The frozen experiments use **11 prior chat messages** in every simulation round, the predictor-training median. Payoff change comes from the preceding simulated formal offer. Scenario bootstrap draws carry all ten response seeds and all paired agent values together.

Run `python3 analyze_history_contrasts.py` to regenerate the follow-up plot and two tables from the original seeded scenarios without rewriting the original results.
