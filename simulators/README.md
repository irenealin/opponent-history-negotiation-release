# Opponent simulators

The [scenario file](scenarios.json) contains 30 replay examples for the four agents. Within each scenario, every agent receives the same priorities, four-offer budget, chat-count schedule, and random draw for each round. The response depends on the chosen offer. For example, the simulator accepts an offer with a 70% acceptance probability when the saved draw is 0.60.

## Opponent rules

| Scenarios | Response rule | Reference history |
| --- | --- | --- |
| 6 human-trained logistic | Separate pooled logistic model fit on simulator-training games | Actual predictor-training responses from six indexed responders |
| 18 controlled logistic | Simulator logit plus a known reference offset and a current shift of −1, 0, or +1 | Six generated first-offer responses per history, shared across all three shifts |
| 6 noisy threshold | Accept with probability 90% at or above the cutoff and 10% below it | Six generated first-offer responses from the same threshold rule |

All three scenario families use synthetic item priorities. In the human-trained scenarios, real predictor-training histories initialize the personalized agents, and the fitted pooled response model supplies new responses. Controlled logistic reference offsets cycle through −1, 0, and +1. Threshold cutoffs cycle through 12, 16, and 20 points out of 36.

[Synthetic histories](synthetic_references.json) use synthetic IDs and live in a separate file. Actual histories are resolved via the frozen predictor-training index. Both kinds of histories are scored with the agent model’s shared coefficients when initializing an agent. The response model supplies episode labels independently of the agent’s current belief.

## Held-out human check

The [response model](response_model.json) was fit on 227 simulator-training decisions. It uses the four contextual features with scaling from those games, a fixed shared slope prior SD of 2, and a fixed intercept prior SD of 5. No validation data was used for fitting or tuning. The [results](validation_results.json) use all 167 binary validation decisions, including 148 accepts and 19 rejects.

| Model | Log loss | Brier score |
| --- | ---: | ---: |
| Simulator-training acceptance rate | 0.35440 | 0.10084 |
| Human-trained logistic simulator | 0.26216 | 0.07760 |

This table shows how well the simulator predicts individual responses in held-out validation games. The [experiment results](../experiments/README.md) cover the separate comparisons of agent payoffs and human test predictions.

## Reproduce

```sh
python3 opponent_simulators.py
python3 -m unittest -v test_opponent_simulators
```

Read [`run_scenario()`](../opponent_simulators.py) to trace how one response is drawn and passed to the episode runner. Scenario and reference generation use seed 329.
