# fit the human-response simulator and generate reusable opponent scenarios
import json
import random
from collections import defaultdict
from itertools import permutations

import numpy as np
from scipy.special import expit

from belief_update import shared_logit
from fit_acceptance import FEATURES, INTERCEPT_SD, ROOT, design, fit, read_csv
from offer_environment import ALLOCATIONS, ITEMS, chat_schedule, priority_weights, run_episode

SEED = 329
BUDGET = 4
SHARED_SD = 2.0


def fit_response_model(training):
    """Fit the separate pooled logistic simulator on simulator-training rows."""
    x, y = design(training, FEATURES)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    beta, _ = fit(np.c_[np.ones(len(x)), (x - mean) / scale], y, None, 0, SHARED_SD, 1)
    return {
        "features": FEATURES, "mean": mean.tolist(), "scale": scale.tolist(),
        "coefficients": beta[1:].tolist(), "intercept": float(beta[0]),
        "priors": {"intercept_sd": INTERCEPT_SD, "shared_sd": SHARED_SD},
    }


def heldout_scores(model, validation, training_rate):
    """Compare simulator and constant-baseline probabilities on validation rows."""
    y = np.array([int(row["accepted"]) for row in validation])
    logits = np.array([shared_logit(model, row) for row in validation])
    baseline = np.full(len(y), np.log(training_rate / (1 - training_rate)))
    return {
        "decisions": len(y), "accepts": int(y.sum()), "rejects": int(len(y) - y.sum()),
        **{name: {
            "log_loss": float(np.logaddexp(0, (1 - 2 * y) * scores).mean()),
            "brier": float(np.mean((expit(scores) - y)**2)),
        } for name, scores in (("simulator", logits), ("constant", baseline))},
    }


def response_probability(rule, model, features):
    """Apply the selected logistic or noisy threshold response rule."""
    if rule["kind"] == "threshold":
        return 1 - rule["noise"] if features["normalized_payoff"] >= rule["cutoff"] else rule["noise"]
    return float(expit(shared_logit(model, features) + rule.get("offset", 0)))


def run_scenario(agent, scenario, agent_model, simulator_model, references):
    """Run an agent using the scenario’s saved response draws."""
    draws = iter(scenario["uniforms"])

    def respond(_offer, features):
        return int(next(draws) < response_probability(scenario["rule"], simulator_model, features))

    return run_episode(agent, agent_model, scenario["agent_priorities"],
                       scenario["opponent_priorities"], respond, scenario["chat_counts"], references)


def synthetic_history(history_id, rule, model, priorities, chat_count, rng):
    """Generate separate first-offer records with a known response rule."""
    weights = priority_weights(priorities)
    records = []
    for i, share in enumerate(rng.sample(ALLOCATIONS, 6)):
        points = sum(quantity * weight for quantity, weight in zip(share, weights))
        features = dict(normalized_payoff=points / 36, dialogue_turn_count=chat_count,
                        normalized_payoff_change=None, has_previous_offer=0)
        label = int(rng.random() < response_probability(rule, model, features))
        records.append(dict(response_id=f"{history_id}:{i}", features=features, accepted=label))
    return records


def generate_scenarios(simulator, human_ids, counts, seed=SEED):
    """Create paired human-trained, shifted-logistic, and threshold scenarios."""
    rng = random.Random(seed)
    schedule = chat_schedule(counts, BUDGET)
    rankings = list(permutations(ITEMS))
    scenarios, synthetic = [], {}

    for i, opponent in enumerate(rankings):
        base = dict(agent_priorities=rankings[(i + 1) % len(rankings)],
                    opponent_priorities=opponent, chat_counts=schedule,
                    uniforms=[rng.random() for _ in schedule])
        scenarios.append(dict(base, scenario_id=f"human_model_{i}", rule={"kind": "logistic"},
                              reference_source="human", history_id=human_ids[i]))

        history_id = f"synthetic_logistic_{i}"
        offset = (-1, 0, 1)[i % 3]
        synthetic[history_id] = synthetic_history(
            history_id, {"kind": "logistic", "offset": offset}, simulator, opponent, schedule[0], rng
        )
        for delta in (-1, 0, 1):
            scenarios.append(dict(base, scenario_id=f"{history_id}_delta_{delta:+d}",
                                  rule={"kind": "logistic", "offset": offset + delta},
                                  reference_source="synthetic", history_id=history_id,
                                  reference_offset=offset, delta=delta))

        history_id = f"synthetic_threshold_{i}"
        rule = {"kind": "threshold", "cutoff": (12, 16, 20)[i % 3] / 36, "noise": 0.10}
        synthetic[history_id] = synthetic_history(history_id, rule, simulator, opponent, schedule[0], rng)
        scenarios.append(dict(base, scenario_id=history_id, rule=rule,
                              reference_source="synthetic", history_id=history_id))
    return scenarios, synthetic


def scenario_references(scenario, agent_model, human, synthetic):
    """Resolve one history source and compute reference logits for the agent."""
    records = (human if scenario["reference_source"] == "human" else synthetic)[scenario["history_id"]]
    return [(r["response_id"], shared_logit(agent_model, r["features"]), r["accepted"]) for r in records]


def training_inputs():
    """Load indexed human references, simulator training, and validation rows."""
    assignments = {r["game_id"]: r["partition"] for r in read_csv("splits/game_assignments.csv")}
    index = {(r["responder_global_id"], r["response_turn_id"])
             for r in read_csv("splits/reference_history_index.csv")}
    human, counts = defaultdict(list), []
    training, validation, found = [], [], set()
    for row in read_csv("acceptance_decisions.csv"):
        partition = assignments[row["game_id"]]
        if partition == "simulator_train":
            training.append(row)
        elif partition == "validation":
            validation.append(row)
        elif partition == "predictor_train":
            person, turn = row["responder_global_id"], row["response_turn_id"]
            if (person, turn) in index:
                found.add((person, turn))
                counts.append(int(row["dialogue_turn_count"]))
                human[person].append(dict(response_id=turn, features={k: row[k] for k in FEATURES},
                                          accepted=int(row["accepted"])))
    if found != index or len(counts) != len(index):
        raise ValueError("Predictor-training references differ from the frozen index")
    return training, validation, human, counts


def main():
    """Save the simulator, its validation scores, and the replay scenarios."""
    training, validation, human, counts = training_inputs()
    simulator = fit_response_model(training)
    rate = np.mean([int(r["accepted"]) for r in training])
    scores = heldout_scores(simulator, validation, rate)
    results = dict(training_decisions=len(training), training_rate=float(rate), validation=scores)
    scenarios, synthetic = generate_scenarios(simulator, sorted(human)[:6], counts)
    output = ROOT / "simulators"
    output.mkdir(exist_ok=True)
    for name, data in (("response_model", simulator), ("validation_results", results),
                       ("scenarios", dict(seed=SEED, scenarios=scenarios)),
                       ("synthetic_references", synthetic)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
