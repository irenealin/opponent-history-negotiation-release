import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

from belief_update import OffsetBelief


class BeliefUpdateTest(unittest.TestCase):
    def test_accept_and_reject(self):
        prior = OffsetBelief.population(4)
        self.assertAlmostEqual(prior.predict(0), 0.5)
        after_accept = prior.update(0, 1).predict(0)
        after_reject = prior.update(0, 0).predict(0)
        self.assertGreater(after_accept, 0.5)
        self.assertLess(after_reject, 0.5)
        self.assertAlmostEqual(after_accept + after_reject, 1)
        self.assertAlmostEqual(prior.predict(0), 0.5)

    def test_reference_replay(self):
        references = [("turn_1", 0.5, 0), ("turn_2", -1.0, 1)]
        prior = OffsetBelief.population(4)
        replay = prior.update(0.5, 0).update(-1.0, 1)
        personalized = OffsetBelief.personalized(4, references)
        np.testing.assert_allclose(personalized.log_mass, replay.log_mass)
        np.testing.assert_array_equal(OffsetBelief.personalized(4, []).log_mass, prior.log_mass)
        with self.assertRaises(ValueError):
            OffsetBelief.personalized(4, references + references[:1])

    def test_extreme_surprises_stay_normalized(self):
        belief = OffsetBelief.population(4)
        for _ in range(100):
            belief = belief.update(1000, 0).update(-1000, 1)
        self.assertTrue(np.isfinite(belief.log_mass).all())
        self.assertAlmostEqual(np.exp(belief.log_mass).sum(), 1)
        self.assertEqual(belief.predict(-1000), 0)
        self.assertAlmostEqual(belief.predict(1000), 1)

    def test_grid_refinement_and_integration(self):
        references = [(str(i), logit, label) for i, (logit, label)
                      in enumerate([(0.5, 0), (-1, 1), (2, 0)])]
        for query in (-4, 0, 3):
            coarse = OffsetBelief.personalized(4, references).predict(query)
            fine = OffsetBelief.personalized(4, references, points=1601).predict(query)
            def density(offset):
                return norm.pdf(offset, scale=4) * np.prod([
                    expit((2 * label - 1) * (logit + offset))
                    for _, logit, label in references
                ])
            exact = quad(lambda a: expit(query + a) * density(a), -np.inf, np.inf)[0]
            exact /= quad(density, -np.inf, np.inf)[0]
            self.assertAlmostEqual(coarse, fine, places=8)
            self.assertAlmostEqual(coarse, exact, places=8)


if __name__ == "__main__":
    unittest.main()
