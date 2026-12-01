import json
import unittest

from fit_acceptance import ROOT, read_csv
from offer_environment import AGENTS
from opponent_simulators import (
    fit_response_model, generate_scenarios, response_probability, run_scenario,
    scenario_references, training_inputs,
)


class OpponentSimulatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        training, validation, cls.human, cls.counts = training_inputs()
        cls.training, cls.validation = training, validation
        cls.model = fit_response_model(training)
        cls.agent_model = json.loads((ROOT / "models/acceptance_models.json").read_text())[
            "hierarchical_personalized"
        ]
        cls.scenarios, cls.synthetic = generate_scenarios(cls.model, sorted(cls.human)[:6], cls.counts)

    def test_frozen_model_and_disjoint_games(self):
        self.assertEqual((len(self.training), len(self.validation)), (227, 167))
        self.assertTrue({r["game_id"] for r in self.training}.isdisjoint(
            r["game_id"] for r in self.validation
        ))
        expected = json.loads((ROOT / "simulators/response_model.json").read_text())
        self.assertAlmostEqual(self.model["intercept"], expected["intercept"], places=5)
        for actual, saved in zip(self.model["coefficients"], expected["coefficients"], strict=True):
            self.assertAlmostEqual(actual, saved, places=5)

    def test_scenarios_reproduce_and_keep_reference_sources_separate(self):
        expected = json.loads((ROOT / "simulators/scenarios.json").read_text())["scenarios"]
        self.assertEqual(json.loads(json.dumps(self.scenarios)), expected)
        expected = json.loads((ROOT / "simulators/synthetic_references.json").read_text())
        self.assertEqual(self.synthetic, expected)
        actual_ids = {r["response_id"] for records in self.human.values() for r in records}
        synthetic_ids = {r["response_id"] for records in self.synthetic.values() for r in records}
        self.assertTrue(actual_ids.isdisjoint(synthetic_ids))

    def test_controlled_deltas_and_threshold(self):
        for i in range(6):
            group = [s for s in self.scenarios if s["history_id"] == f"synthetic_logistic_{i}"]
            self.assertEqual([s["delta"] for s in group], [-1, 0, 1])
            self.assertTrue(all(s["uniforms"] == group[0]["uniforms"] for s in group))
            features = self.synthetic[group[0]["history_id"]][0]["features"]
            rates = [response_probability(s["rule"], self.model, features) for s in group]
            self.assertLess(rates[0], rates[1])
            self.assertLess(rates[1], rates[2])
        rule = {"kind": "threshold", "cutoff": 0.5, "noise": 0.10}
        self.assertEqual(response_probability(rule, self.model, {"normalized_payoff": 0.49}), 0.1)
        self.assertEqual(response_probability(rule, self.model, {"normalized_payoff": 0.5}), 0.9)

    def test_every_scenario_replays_across_all_four_agents(self):
        self.assertEqual(len(self.scenarios), 30)
        for scenario in self.scenarios:
            references = scenario_references(scenario, self.agent_model, self.human, self.synthetic)
            for agent in AGENTS:
                args = (agent, scenario, self.agent_model, self.model, references)
                first = run_scenario(*args)
                second = run_scenario(*args)
                self.assertEqual(first.steps, second.steps)
                self.assertEqual(first.agent_payoff, second.agent_payoff)
                self.assertEqual(first.opponent_payoff, second.opponent_payoff)

    def test_agent_information_and_single_offer_invariants(self):
        assignments = {r["game_id"]: r["partition"] for r in read_csv("splits/game_assignments.csv")}
        decisions = {r["response_turn_id"]: r for r in read_csv("acceptance_decisions.csv")}
        for person, records in self.human.items():
            for record in records:
                row = decisions[record["response_id"]]
                self.assertEqual(row["responder_global_id"], person)
                self.assertEqual(assignments[row["game_id"]], "predictor_train")
        for scenario in self.scenarios:
            references = scenario_references(scenario, self.agent_model, self.human, self.synthetic)
            short = dict(scenario, chat_counts=scenario["chat_counts"][:1])
            for start in ("population", "personalized"):
                args = (short, self.agent_model, self.model, references)
                fixed = run_scenario(f"{start}_fixed", *args)
                adaptive = run_scenario(f"{start}_adaptive", *args)
                self.assertEqual(fixed.steps, adaptive.steps)
            for mode in ("fixed", "adaptive"):
                args = (scenario, self.agent_model, self.model, ())
                pop = run_scenario(f"population_{mode}", *args)
                personal = run_scenario(f"personalized_{mode}", *args)
                self.assertEqual(pop.steps, personal.steps)
            changed_rule = dict(short, rule={"kind": "logistic", "offset": 20})
            baseline = run_scenario("personalized_adaptive", short, self.agent_model,
                                    self.model, references).steps[0]
            shifted = run_scenario("personalized_adaptive", changed_rule, self.agent_model,
                                   self.model, references).steps[0]
            self.assertEqual(baseline.offer, shifted.offer)
            self.assertEqual(baseline.predicted_acceptance, shifted.predicted_acceptance)


if __name__ == "__main__":
    unittest.main()
