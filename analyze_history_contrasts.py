# Follow-up comparisons on the original paired simulation scenarios.
from collections import defaultdict

import numpy as np

from opponent_simulators import training_inputs
from plot_experiments import save_contrast_plot
from run_experiments import BUDGETS, OUTPUT, interval, load, save_table, simulation_results

CONTRASTS = {
    "history_with_updating": {"personalized_adaptive": 1, "population_adaptive": -1},
    "updating_with_history": {"personalized_adaptive": 1, "personalized_fixed": -1},
    "updating_without_history": {"population_adaptive": 1, "population_fixed": -1},
    "history_without_updating": {"personalized_fixed": 1, "population_fixed": -1},
    "extra_updating_gain_with_history": {
        "personalized_adaptive": 1, "personalized_fixed": -1,
        "population_adaptive": -1, "population_fixed": 1,
    },
}


def summarize(values, weights):
    """Estimate a scenario-paired mean difference and percentile interval."""
    low, high = interval(weights @ values)
    return dict(mean_difference=float(values.mean()), ci_low=float(low), ci_high=float(high))


def main():
    """Replay the frozen scenarios and save the follow-up contrast plot and tables."""
    model = load("models/acceptance_models.json")["hierarchical_personalized"]
    simulator = load("simulators/response_model.json")
    _, _, human, counts = training_inputs()
    keys, data, weights = simulation_results(model, simulator, human, np.median(counts), save=False)
    groups = defaultdict(dict)
    for (family, size, budget, shift, agent), values in zip(keys, data):
        groups[family, size, budget, shift][agent] = values

    rows, history_gaps = [], {}
    for (family, size, budget, shift), condition in sorted(groups.items()):
        if size == 0:
            for mode in ("fixed", "adaptive"):
                np.testing.assert_array_equal(condition[f"population_{mode}"], condition[f"personalized_{mode}"])
        if budget == 1:
            for start in ("population", "personalized"):
                np.testing.assert_array_equal(condition[f"{start}_fixed"], condition[f"{start}_adaptive"])
        for name, signs in CONTRASTS.items():
            differences = sum(sign * condition[agent][:, 0] for agent, sign in signs.items())
            result = summarize(differences, weights)
            rows.append(dict(family=family, history_size=size, max_offers=budget, shift=shift,
                             contrast=name, **result))
            if name == "history_with_updating":
                history_gaps[family, size, shift, budget] = result
    save_table("history_contrasts.csv", rows)
    save_contrast_plot(OUTPUT / "history_contrasts.svg", rows)

    catch_up = []
    for family, size, shift in sorted({key[:3] for key in history_gaps if key[1] > 0}):
        estimates = {budget: history_gaps[family, size, shift, budget] for budget in BUDGETS}
        budget = next((budget for budget in BUDGETS if estimates[budget]["mean_difference"] >= 0), None)
        result = estimates[budget] if budget is not None else {}
        catch_up.append(dict(family=family, history_size=size, shift=shift,
                             smallest_tested_budget=budget or "",
                             mean_difference=result.get("mean_difference", ""),
                             ci_low=result.get("ci_low", ""), ci_high=result.get("ci_high", ""),
                             status=("no catch-up within the tested budgets" if budget is None else
                                     "ordering uncertain" if result["ci_low"] <= 0 <= result["ci_high"] else
                                     "interval above zero")))
    save_table("history_catch_up.csv", catch_up)


if __name__ == "__main__":
    main()
