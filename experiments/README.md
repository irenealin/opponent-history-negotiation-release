# Results from the frozen experiments

The [evaluation design](DESIGN.md) was set before scoring the final test. Every model in the human comparison made predictions for the same 99 decisions from 66 responders in 78 games. The uncertainty estimate comes from resampling 62 groups that keep decisions from the same person or game together.

For the main takeaways and direct comparisons between agents, start with the [follow-up findings](FINDINGS.md).

## Human prediction

| Model | Mean log loss ↓ | Accuracy ↑ | Rejection recall ↑ |
| --- | ---: | ---: | ---: |
| Constant | 0.584 | 75.8% | 0.0% |
| Value-only | 0.511 | 79.8% | 16.7% |
| Pooled contextual | 0.400 | 86.9% | 50.0% |
| Hierarchical personalized | 0.366 | 85.9% | 58.3% |
| Shuffled identity | 0.741 | 75.8% | 12.9% |

The [prediction table](human_prediction.csv) includes 95% bootstrap intervals and paired log-loss differences relative to pooled contextual. The shuffled row averages 200 assignments of fitted offsets to different responder IDs.

## Simulation payoff plots

- [Payoff versus reference history size](payoff_vs_reference_decisions.svg)
- [Payoff versus maximum offers](payoff_vs_maximum_offers.svg)
- [Payoff versus behavior shift](payoff_vs_behavior_shift.svg)

Each plot shows mean payoff in the controlled logistic simulations for one factor, averaging equally over the other two. The [full simulation table](simulation_results.csv) contains 240 agent-by-condition rows across the three opponent families. It reports both players’ mean payoffs, agreement rates, mean offers submitted, 95% scenario-bootstrap intervals, and paired payoff differences between adaptive and fixed agents with the same starting belief. Episodes that end without agreement count as zero points for both sides.

The runner saves time by computing the sequence an agent would propose if every offer were rejected. Each response seed reuses that sequence and terminates it at the first acceptance. A replay check against the standard runner covered 4,320 seeded episodes across all four agents, all three budgets, and both players’ item priority orderings.

## Reproduce

Run from the repository root with NumPy and SciPy installed.

```sh
python3 run_experiments.py
```

Read [`outcomes()`](../run_experiments.py) to see how response draws become agreement, payoff, and rounds.
