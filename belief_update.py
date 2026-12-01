# grid posterior for one opponent's acceptance offset
from dataclasses import dataclass

import numpy as np
from scipy.special import log_expit, logsumexp


def shared_logit(model, row):
    """Compute the shared model logit after applying saved feature scaling."""
    return model["intercept"] + sum(
        coefficient * (float(row[feature] or 0) - mean) / scale
        for feature, coefficient, mean, scale in zip(
            model["features"], model["coefficients"], model["mean"], model["scale"]
        )
    )


@dataclass(frozen=True)
class OffsetBelief:
    """Discrete probability distribution over one opponent’s acceptance offset."""
    grid: np.ndarray
    log_mass: np.ndarray

    @classmethod
    def population(cls, offset_sd, points=401):
        """Discretize and normalize the zero-centered Gaussian offset prior."""
        if not np.isfinite(offset_sd) or offset_sd <= 0 or points < 3 or points % 2 == 0:
            raise ValueError("Use a positive finite prior SD and an odd grid size of at least 3")
        standardized_grid = np.linspace(-8, 8, points)
        log_mass = -0.5 * standardized_grid**2
        return cls(offset_sd * standardized_grid, log_mass - logsumexp(log_mass))

    @classmethod
    def personalized(cls, offset_sd, references, points=401):
        """Update the population prior with uniquely identified reference decisions."""
        belief = cls.population(offset_sd, points)
        seen = set()
        for response_id, logit, accepted in references:
            if response_id in seen:
                raise ValueError(f"Duplicate reference response: {response_id}")
            seen.add(response_id)
            belief = belief.update(logit, accepted)
        return belief

    def update(self, logit, accepted):
        """Condition on one binary response and return a new normalized belief."""
        if not np.isfinite(logit) or accepted not in (0, 1):
            raise ValueError("Expected a finite shared logit and a binary response")
        signed_logit = (2 * accepted - 1) * (logit + self.grid)
        log_mass = self.log_mass + log_expit(signed_logit)
        return OffsetBelief(self.grid, log_mass - logsumexp(log_mass))

    def predict(self, logit):
        """Average acceptance probabilities over the current offset distribution."""
        if not np.isfinite(logit):
            raise ValueError("Expected a finite shared logit")
        return float(np.exp(logsumexp(self.log_mass + log_expit(logit + self.grid))))
