# Milestone 7 — Frozen evaluation design

## Human prediction

Join the frozen game assignment and reference index to select final-test decisions with a predictor-training history. Use the four saved models without refitting. For the identity control, permute the full mapping from training responder IDs to fitted offsets 200 times (seed 701). One permutation applies to every decision by the same person. Report the mean metric across permutations. Keep the shared coefficients, test features, and fitted offsets fixed.

Mean natural-log loss is primary. Accuracy and rejection recall use a 0.5 threshold, with ties classified as acceptance. Use 1,000 bootstrap replicates, resampling connected components of the eligible game–responder graph. A game or responder stays intact, and models use the same draws. Report percentile 95% intervals.

## Simulation

Seed 702 generates 200 paired scenario templates. Each contains two item priority rankings, a logistic reference offset drawn from −1, 0, and +1, a noisy threshold cutoff drawn from 12, 16, and 20 points, five synthetic reference allocations, and ten independent seeded streams of five response uniforms. Assign actual predictor-training histories with at least five decisions to the human-trained scenarios. Reference prefixes follow released response-ID order for those histories. This ordering is deterministic and carries no established time meaning.

Evaluate the full k = 0, 1, 3, 5 and H = 1, 3, 5 grid for all four agents. The controlled logistic opponent uses all three shifts (−1, 0, +1) with the same reference history and response draws. The human-trained and threshold families have a single unshifted condition. All agents use the same saved agent model, median predictor-training chat count, and a deterministic tie-break. Simulated opponent labels use the separate simulator model or the threshold rule. Synthetic history records are generated independently of episode draws.

Use the same ten response streams across agents and treatment conditions within each scenario. Report mean agent and opponent points including zeros on failure, agreement rate, and mean number of submitted offers. Use 1,000 percentile bootstrap replicates that resample the 200 whole scenario templates and retain their ten seeds and paired results. Payoff plots show marginal averages over the other controlled-logistic factors. Equal weight goes to every displayed factor combination.
