# Milestone 5 — Run offer-only episodes

All four agents compare the same 64 allocations and maximize predicted acceptance probability times their own points. The shared model uses the opponent's points and simulated context. Read [`run_episode()`](offer_environment.py) to trace a round.

## Run an episode

Pass the same saved hierarchical model to each agent, both players' item rankings in high-to-low order, a response callback, and one chat-count proxy per allowed offer. The callback receives the proposal and the contextual features and must return 1 for accept or 0 for reject. The runner returns the offer trace, final payoffs, and the agent's final belief.

Allocations are tuples in Food, Water, Firewood order. Each entry is the proposing agent's share, from zero to three. The opponent receives the remainder. Each player scores their own share at 5, 4, and 3 points per package in priority order. Exact score ties keep the first offer in lexicographic allocation order. Acceptance ends the episode. Rejection removes the offer. Exhausting the budget gives both players zero points.

| Agent key | Initialization | Updates after a response |
| --- | --- | --- |
| `population_fixed` | Fitted population prior | No |
| `population_adaptive` | Fitted population prior | Yes |
| `personalized_fixed` | Prior conditioned on training references | No |
| `personalized_adaptive` | Prior conditioned on training references | Yes |

Reference triples contain a response ID, a shared logit computed from the historical row, and a binary label. They come from the frozen predictor-training index. The shared logit excludes the saved individual offset. The adaptive agents update even on a terminal acceptance, which lets callers inspect the final belief.

## Map rounds to model inputs

The default uses the predictor-training median of **11 prior chat messages** in every round. The sensitivity mapping increases linearly from the training 25th percentile (10) to the 75th percentile (12) across the offer budget. A one-offer episode uses the median under either mapping.

The opponent's payoff is scaled by 36. For subsequent offers, the payoff change is the current opponent payoff minus the preceding opponent payoff, divided by 36. The first offer has no previous offer. The shared scorer fills the missing change with zero, as in model fitting.

## Check sensitivity and stopping rules

Run from the repo root.

```sh
python3 -m unittest -v test_belief_update test_offer_environment
python3 check_offer_context.py
```

The sensitivity check uses a four-offer budget, two synthetic opponent rankings, three point thresholds, and three reference histories from predictor training. The scripted opponent accepts any offer meeting its threshold. These paired scenarios exercise the runner. They provide no estimate of performance against humans or a fitted simulator.

| Agent | Paired scenarios | Changed offer sequences | Agreements under each mapping | Maximum probability shift |
| --- | ---: | ---: | ---: | ---: |
| Population-fixed | 18 | 0 | 9 | 0.16 percentage points |
| Population-adaptive | 18 | 0 | 18 | 0.15 percentage points |
| Personalized-fixed | 18 | 0 | 15 | 0.25 percentage points |
| Personalized-adaptive | 18 | 0 | 18 | 0.25 percentage points |

The tests cover all 64 distinct offers under repeated rejection, allocation conservation, payoffs, previous-offer features, immediate stopping after acceptance, and the four belief behaviors.
