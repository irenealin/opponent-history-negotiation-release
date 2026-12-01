# Acceptance models

Model fitting uses **593 predictor-training decisions**. Prior selection uses the same **83 eligible validation decisions** for each model. Those validation rows cover 61 responders, with 73 accepts and 10 rejects. See the [experiment results](../experiments/README.md) for the separate final-test comparison.

## Validation results

Lower log loss indicates better probability predictions on this validation cohort.

| Model | Log loss | Shared slope prior SD | Opponent offset prior SD |
| --- | ---: | ---: | ---: |
| Constant | 0.37114 | — | — |
| Value-only | 0.34707 | 16 | — |
| Pooled contextual | 0.22259 | 16 | — |
| Hierarchical personalized | 0.15778 | 16 | 4 |

The constant baseline predicts the training acceptance rate, 505/593. A shared slope prior standard deviation of 16 was the upper end of the grid for all three logistic models. The validation losses were used to select priors.

## What each model uses

- **Value-only** uses the responder's normalized payoff.
- **Pooled contextual** adds prior chat-turn count, payoff change, and the previous-offer indicator.
- **Hierarchical personalized** uses those same features and fits an extra term for each responder. That term can raise or lower their predicted chance of accepting, and the prior pulls it toward zero.

Missing payoff change is filled with zero before standardization, and the previous-offer indicator records which rows have an earlier offer. Feature means and standard deviations come from predictor training. The logistic models maximize the posterior under independent zero-mean Gaussian priors. The intercept prior standard deviation is fixed at 5.

## Score a decision

1. Standardize each feature with its saved mean and scale.
2. Multiply each standardized feature by its coefficient and sum the terms.
3. Add the intercept and, for the personalized model, the responder's offset. Use zero for a responder with no saved offset.
4. Apply the sigmoid to convert the logit to an acceptance probability.

The constant model returns its stored probability. Parameters and prior trials are saved in [acceptance_models.json](acceptance_models.json) and [validation_results.json](validation_results.json).

## Rebuild

Install the dependencies from the [repository setup instructions](../README.md#set-up), then run the following command from the repository root.

```sh
python3 fit_acceptance.py
```
