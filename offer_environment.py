# offer-only episodes. Allocations are the proposing agent's quantities
from dataclasses import dataclass
from itertools import product

import numpy as np

from belief_update import OffsetBelief, shared_logit
from build_acceptance_dataset import ITEMS, MAX_POINTS, WEIGHTS

ALLOCATIONS = tuple(product(range(4), repeat=len(ITEMS)))
AGENTS = {
    "population_fixed": (False, False),
    "population_adaptive": (False, True),
    "personalized_fixed": (True, False),
    "personalized_adaptive": (True, True),
}


def chat_schedule(training_counts, max_offers, mode="median"):
    """Map each allowed offer to a chat-count proxy from predictor training."""
    if not 1 <= max_offers <= len(ALLOCATIONS):
        raise ValueError("Expected an offer budget between 1 and 64")
    median = float(np.median(training_counts))
    if mode == "median" or (mode == "rising" and max_offers == 1):
        return (median,) * max_offers
    if mode == "rising":
        low, high = np.percentile(training_counts, [25, 75])
        return tuple(np.linspace(low, high, max_offers))
    raise ValueError(f"Unknown chat mapping: {mode}")


def priority_weights(priorities):
    """Convert high-to-low item priorities to weights in allocation order."""
    if len(priorities) != len(ITEMS) or set(priorities) != set(ITEMS):
        raise ValueError("Priorities must rank Food, Water, and Firewood exactly once")
    values = dict(zip(priorities, (WEIGHTS[rank] for rank in ("High", "Medium", "Low"))))
    return tuple(values[item] for item in ITEMS)


@dataclass(frozen=True)
class Offer:
    """Valid allocation and the point payoff each player would get on acceptance."""
    agent_share: tuple
    opponent_share: tuple
    agent_payoff: int
    opponent_payoff: int


@dataclass(frozen=True)
class Step:
    """One submitted offer with its model inputs, predicted probability, and response."""
    offer: Offer
    features: dict
    predicted_acceptance: float
    accepted: bool


@dataclass(frozen=True)
class Episode:
    """Completed negotiation with its offer trace, points, and final agent belief."""
    steps: tuple
    agent_payoff: int
    opponent_payoff: int
    final_belief: OffsetBelief


def run_episode(agent, model, agent_priorities, opponent_priorities, respond, chat_counts,
                references=()):
    """Run one agent against a binary response callback until agreement or exhaustion."""
    personalized, adaptive = AGENTS[agent]
    if not 1 <= len(chat_counts) <= len(ALLOCATIONS):
        raise ValueError("Expected a chat count for each of 1 to 64 allowed offers")
    if any(not np.isfinite(count) or count < 0 for count in chat_counts):
        raise ValueError("Chat counts must be finite and nonnegative")
    agent_weights = priority_weights(agent_priorities)
    opponent_weights = priority_weights(opponent_priorities)
    offset_sd = model["priors"]["offset_sd"]
    belief = (OffsetBelief.personalized(offset_sd, references) if personalized
              else OffsetBelief.population(offset_sd))

    offers = {}
    for share in ALLOCATIONS:
        other = tuple(3 - count for count in share)
        offers[share] = Offer(share, other, sum(a * b for a, b in zip(share, agent_weights)),
                              sum(a * b for a, b in zip(other, opponent_weights)))

    steps = []
    previous_payoff = None

    def score(offer):
        features = {
            "normalized_payoff": offer.opponent_payoff / MAX_POINTS,
            "dialogue_turn_count": chat_count,
            "normalized_payoff_change": (None if previous_payoff is None else
                                         (offer.opponent_payoff - previous_payoff) / MAX_POINTS),
            "has_previous_offer": int(previous_payoff is not None),
        }
        logit = shared_logit(model, features)
        return belief.predict(logit), logit, features, offer

    for chat_count in chat_counts:
        probability, logit, features, offer = max(
            map(score, offers.values()), key=lambda candidate: candidate[0] * candidate[3].agent_payoff
        )
        response = respond(offer, features.copy())
        if response not in (0, 1):
            raise ValueError("Opponent response must be 0 or 1")
        steps.append(Step(offer, features, probability, bool(response)))
        if adaptive:
            belief = belief.update(logit, response)
        if response:
            return Episode(tuple(steps), offer.agent_payoff, offer.opponent_payoff, belief)
        del offers[offer.agent_share]
        previous_payoff = offer.opponent_payoff
    return Episode(tuple(steps), 0, 0, belief)
