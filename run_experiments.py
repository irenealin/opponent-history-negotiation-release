# Run the frozen human and simulation evaluations
import csv
import json
from collections import defaultdict
from functools import lru_cache
from itertools import permutations, product

import numpy as np
from scipy.special import expit, log_expit

from belief_update import OffsetBelief, shared_logit
from fit_acceptance import ROOT, read_csv
from offer_environment import AGENTS, ALLOCATIONS, ITEMS, priority_weights
from opponent_simulators import response_probability, training_inputs

OUTPUT = ROOT / "experiments"
SIZES, BUDGETS, SHIFTS = (0, 1, 3, 5), (1, 3, 5), (-1, 0, 1)
SIM_METRICS = ("agent_payoff", "opponent_payoff", "agreement_rate", "rounds")


def load(path):
    return json.loads((ROOT / path).read_text())


def save_table(name, rows):
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    return np.quantile(values, [0.025, 0.975], axis=0)


def human_results(models, people):
    """Evaluate frozen predictors and the identity control on eligible test decisions."""
    assignments = {r["game_id"]: r["partition"] for r in read_csv("splits/game_assignments.csv")}
    test = [r for r in read_csv("acceptance_decisions.csv")
            if assignments[r["game_id"]] == "final_test" and r["responder_global_id"] in people]
    labels = np.array([int(r["accepted"]) for r in test])
    reject = labels == 0
    speakers = [r["responder_global_id"] for r in test]
    games = [r["game_id"] for r in test]
    parent = {key: key for key in speakers + games}

    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key

    for speaker, game in zip(speakers, games):
        parent[root(speaker)] = root(game)
    _, cluster = np.unique([root(speaker) for speaker in speakers], return_inverse=True)
    n_clusters = len(np.unique(cluster))
    rng = np.random.default_rng(701)
    offsets = models["hierarchical_personalized"]["offsets"]
    ids = sorted(offsets)
    index = {speaker: i for i, speaker in enumerate(ids)}
    values = np.array([offsets[speaker] for speaker in ids])
    positions = [index[speaker] for speaker in speakers]
    shared = np.array([shared_logit(models["hierarchical_personalized"], r) for r in test])
    logits = {"constant": np.full(len(test), np.log(models["constant"]["probability"] /
                                                    (1 - models["constant"]["probability"])))}
    for name in ("value_only", "pooled_contextual"):
        logits[name] = np.array([shared_logit(models[name], r) for r in test])
    logits["hierarchical_personalized"] = shared + values[positions]
    logits["shuffled_identity"] = shared + np.array([rng.permutation(values)[positions] for _ in range(200)])

    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=1000)[:, cluster]
    sizes, rejects = weights.sum(axis=1), weights @ reject
    pooled_loss = np.logaddexp(0, (1 - 2 * labels) * logits["pooled_contextual"])
    result = []
    for name, logit in logits.items():
        loss = np.logaddexp(0, (1 - 2 * labels) * logit)
        correct = (logit >= 0) == labels
        caught = (logit < 0) & reject
        contributions = np.stack([np.atleast_2d(a).mean(axis=0) for a in (loss, correct, caught)], axis=1)
        point = contributions.sum(axis=0) / [len(test), len(test), reject.sum()]
        boot = (weights @ contributions) / np.c_[sizes, sizes, np.where(rejects, rejects, np.nan)]
        row = dict(model=name, decisions=len(test), responders=len(set(speakers)), games=len(set(games)),
                   clusters=n_clusters, accepts=int(labels.sum()), rejects=int(reject.sum()))
        for metric, value, (low, high) in zip(
            ("log_loss", "accuracy", "rejection_recall"), point, np.nanquantile(boot, [0.025, 0.975], axis=0).T
        ):
            row.update({metric: value, f"{metric}_low": low, f"{metric}_high": high})
        delta = contributions[:, 0] - pooled_loss
        low, high = interval((weights @ delta) / sizes)
        row.update(log_loss_delta_vs_pooled=delta.mean(),
                   log_loss_delta_vs_pooled_low=low, log_loss_delta_vs_pooled_high=high)
        result.append(row)
    save_table("human_prediction.csv", result)


def features(points, previous, chat):
    """Build simulator-round inputs in the same units used for training."""
    return dict(normalized_payoff=points / 36, dialogue_turn_count=chat,
                normalized_payoff_change=None if previous is None else (points - previous) / 36,
                has_previous_offer=int(previous is not None))


def offer_paths(model, chat):
    # the continuing path contains only rejections, regardless of response seed 
    prior = OffsetBelief.population(model["priors"]["offset_sd"])
    allocations = np.asarray(ALLOCATIONS)

    # Allocations with the same opponent payoff share a likelihood at this round.
    @lru_cache(maxsize=None)
    def likelihoods(previous):
        logits = np.array([shared_logit(model, features(p, previous, chat)) for p in range(37)])
        return logits, np.exp(log_expit(logits[:, None] + prior.grid))

    def path(ours, theirs, initial, adaptive):
        own = allocations @ priority_weights(ours)
        other = (3 - allocations) @ priority_weights(theirs)
        available = own.astype(float)
        previous, belief = None, initial
        rounds = []
        for _ in range(max(BUDGETS)):
            logits, likelihood = likelihoods(previous)
            estimated = np.einsum("ij,j->i", likelihood, np.exp(belief.log_mass))
            i = int(np.argmax(estimated[other] * available))
            rounds.append((int(own[i]), int(other[i]), features(int(other[i]), previous, chat)))
            if adaptive:
                belief = belief.update(logits[other[i]], 0)
            available[i] = -np.inf
            previous = int(other[i])
        return rounds

    return prior, path


def outcomes(path, rule, simulator, draws, budget): # simulate the outcomes of a given offer under a response rule and simulator
    """Cut an offer path at each seed’s first acceptance and average its outcomes."""
    probabilities = [response_probability(rule, simulator, f) for _, _, f in path[:budget]]
    accepted = draws[:, :budget] < probabilities
    agreed = accepted.any(axis=1)
    first = accepted.argmax(axis=1)
    payoffs = np.asarray([(ours, theirs) for ours, theirs, _ in path])[first] * agreed[:, None]
    return np.c_[payoffs, agreed, np.where(agreed, first + 1, budget)].mean(axis=0)


def simulation_results(model, simulator, human, chat, *, save=True):
    """Evaluate the fixed simulation grid with paired seeds and scenario intervals."""
    rng = np.random.default_rng(702)
    rankings = list(permutations(ITEMS))
    histories = [sorted(rows, key=lambda r: int(r["response_id"].rsplit("_", 1)[1]))
                 for _, rows in sorted(human.items()) if len(rows) >= max(SIZES)]
    prior, path = offer_paths(model, chat)
    conditions = defaultdict(list)
    for _ in range(200):
        ours, theirs = [rankings[i] for i in rng.integers(len(rankings), size=2)]
        offset = int(rng.choice(SHIFTS))
        cutoff = int(rng.choice((12, 16, 20))) / 36
        draws = rng.random((10, 5))
        predictor_history = histories[rng.integers(len(histories))]
        shares = rng.choice(len(ALLOCATIONS), size=5, replace=False)
        history_features = [features(int(np.dot(ALLOCATIONS[i], priority_weights(theirs))), None, chat)
                            for i in shares]
        logistic = {"kind": "logistic", "offset": offset}
        threshold = {"kind": "threshold", "cutoff": cutoff, "noise": 0.1}
        for family, rule, shifts in (
            ("controlled_logistic", logistic, SHIFTS),
            ("human_trained", {"kind": "logistic"}, (0,)),
            ("noisy_threshold", threshold, (0,)),
        ):
            if family == "human_trained":
                history = [(shared_logit(model, r["features"]), r["accepted"]) for r in predictor_history[:5]]
            else:
                history = [(shared_logit(model, f), int(u < response_probability(rule, simulator, f)))
                           for u, f in zip(rng.random(5), history_features)]
            beliefs = [prior]
            for logit, label in history:
                beliefs.append(beliefs[-1].update(logit, label))
            paths = {}
            for (size, (agent, (personalized, adaptive))) in product(SIZES, AGENTS.items()):
                key = (size if personalized else 0, adaptive)
                if key not in paths:
                    paths[key] = path(ours, theirs, beliefs[key[0]], adaptive)
                for shift, budget in product(shifts, BUDGETS):
                    current = dict(rule, offset=offset + shift) if family == "controlled_logistic" else rule
                    conditions[family, size, budget, shift, agent].append(
                        outcomes(paths[key], current, simulator, draws, budget)
                    )
    keys = list(conditions)
    data = np.array([conditions[key] for key in keys])
    # Each row resamples whole scenarios after averaging their ten paired response seeds.
    weights = rng.multinomial(200, np.full(200, 1 / 200), size=1000) / 200
    rows = []
    for (family, size, budget, shift, agent), values in zip(keys, data):
        point, bounds = values.mean(axis=0), interval(weights @ values)
        row = dict(family=family, history_size=size, max_offers=budget, shift=shift, agent=agent,
                   scenarios=len(values), response_seeds=10)
        for metric, value, (low, high) in zip(SIM_METRICS, point, bounds.T):
            row.update({metric: value, f"{metric}_low": low, f"{metric}_high": high})
        counterpart = agent.removesuffix("_adaptive") + "_fixed"
        if agent.endswith("_adaptive"):
            delta = values[:, 0] - np.array(conditions[family, size, budget, shift, counterpart])[:, 0]
            low, high = interval(weights @ delta)
            row.update(payoff_delta_vs_fixed=delta.mean(), payoff_delta_vs_fixed_low=low,
                       payoff_delta_vs_fixed_high=high)
        else:
            row.update(payoff_delta_vs_fixed="", payoff_delta_vs_fixed_low="",
                       payoff_delta_vs_fixed_high="")
        rows.append(row)
    if save:
        save_table("simulation_results.csv", rows)
    return keys, data, weights


def main():
    """Regenerate the frozen human and simulation results and payoff figures."""
    models = load("models/acceptance_models.json")
    _, _, human, counts = training_inputs()
    human_results(models, human)
    keys, data, weights = simulation_results(models["hierarchical_personalized"],
                                             load("simulators/response_model.json"), human, np.median(counts))
    plot_payoffs(keys, data, weights)


def plot_payoffs(keys, data, weights):
    """Plot controlled-logistic payoffs averaged over the other experimental factors."""
    from plot_experiments import save_plot

    for axis, levels, caption in (
        (1, SIZES, "Reference decisions"),
        (2, BUDGETS, "Maximum offers"),
        (3, SHIFTS, "Behavior shift"),
    ):
        series = {}
        for agent in AGENTS:
            values = np.array([
                data[[i for i, key in enumerate(keys)
                      if key[0] == "controlled_logistic" and key[axis] == level and key[4] == agent],
                     :, 0].mean(axis=0)
                for level in levels
            ])
            series[agent] = (values.mean(axis=1), interval(weights @ values.T))
        save_plot(OUTPUT / f"payoff_vs_{caption.lower().replace(' ', '_')}.svg", caption, levels, series)


if __name__ == "__main__":
    main()
