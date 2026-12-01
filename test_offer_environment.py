import unittest

import numpy as np

from belief_update import OffsetBelief
from offer_environment import AGENTS, chat_schedule, run_episode

PRIORITIES = ("Food", "Water", "Firewood")
MODEL = {
    "features": ["normalized_payoff"], "mean": [0], "scale": [1],
    "coefficients": [4], "intercept": -2, "priors": {"offset_sd": 2},
}


class OfferEnvironmentTest(unittest.TestCase):
    def run_agent(self, agent, respond, counts=(8, 8, 8), references=()):
        return run_episode(agent, MODEL, PRIORITIES, PRIORITIES[::-1], respond, counts, references)

    def test_all_allocations_payoffs_and_exhaustion(self):
        episode = self.run_agent("population_fixed", lambda *_: 0, (8,) * 64)
        self.assertEqual(len({step.offer.agent_share for step in episode.steps}), 64)
        self.assertEqual((episode.agent_payoff, episode.opponent_payoff), (0, 0))
        scores = []
        prior_payoff = None
        for step in episode.steps:
            offer = step.offer
            self.assertTrue(all(0 <= a <= 3 and 0 <= b <= 3 and a+b == 3
                                for a, b in zip(offer.agent_share, offer.opponent_share)))
            f, w, wood = offer.agent_share
            self.assertEqual(offer.agent_payoff, 5*f + 4*w + 3*wood)
            self.assertEqual(offer.opponent_payoff, 3*(3-f) + 4*(3-w) + 5*(3-wood))
            self.assertEqual(step.features["has_previous_offer"], int(prior_payoff is not None))
            expected = None if prior_payoff is None else (offer.opponent_payoff-prior_payoff)/36
            self.assertEqual(step.features["normalized_payoff_change"], expected)
            self.assertEqual(step.features["normalized_payoff"], offer.opponent_payoff/36)
            p = OffsetBelief.population(2).predict(4*offer.opponent_payoff/36-2)
            scores.append(p*offer.agent_payoff)
            prior_payoff = offer.opponent_payoff
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_acceptance_stops_and_only_adaptive_agents_update(self):
        references = [("reference", 0, 0)]
        first_probabilities = {}
        for agent, (personalized, adaptive) in AGENTS.items():
            responses = iter((0, 1))
            episode = self.run_agent(agent, lambda *_: next(responses), references=references)
            self.assertEqual(len(episode.steps), 2)
            first_probabilities[agent] = episode.steps[0].predicted_acceptance
            final = episode.steps[-1].offer
            self.assertEqual((episode.agent_payoff, episode.opponent_payoff),
                             (final.agent_payoff, final.opponent_payoff))
            expected = (OffsetBelief.personalized(2, references) if personalized
                        else OffsetBelief.population(2))
            for step in episode.steps:
                logit = 4*step.offer.opponent_payoff/36-2
                self.assertAlmostEqual(step.predicted_acceptance, expected.predict(logit))
                if adaptive:
                    expected = expected.update(logit, step.accepted)
            np.testing.assert_allclose(episode.final_belief.log_mass, expected.log_mass)
        self.assertEqual(first_probabilities["population_fixed"],
                         first_probabilities["population_adaptive"])
        self.assertEqual(first_probabilities["personalized_fixed"],
                         first_probabilities["personalized_adaptive"])

    def test_chat_counts_feed_each_offer(self):
        self.assertEqual(chat_schedule([4, 8, 12], 3), (8, 8, 8))
        counts = chat_schedule([4, 8, 12], 3, "rising")
        self.assertEqual(counts, (6, 8, 10))
        episode = self.run_agent("population_fixed", lambda *_: 0, counts)
        self.assertEqual(tuple(s.features["dialogue_turn_count"] for s in episode.steps), counts)
