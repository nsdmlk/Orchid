"""Reward distributions with analytic expectations for exact MDP auditing."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CatastropheLoss:
    """Positive loss conditional on a catastrophe, with a specified mean.

    Pareto uses a type-I tail and alpha > 2, so both mean and variance exist.
    The constant control has the same conditional mean but zero variance.
    """

    mean: float = 10.0
    distribution: str = "pareto"
    alpha: float = 3.0

    def __post_init__(self):
        if not np.isfinite(self.mean) or self.mean <= 0:
            raise ValueError("catastrophe mean must be finite and positive")
        if self.distribution not in {"constant", "pareto"}:
            raise ValueError("catastrophe distribution must be constant or pareto")
        if not np.isfinite(self.alpha) or self.alpha <= 2:
            raise ValueError("Pareto alpha must be finite and > 2 (finite variance)")

    def sample(self, rng: np.random.Generator) -> float:
        if self.distribution == "constant":
            return float(self.mean)
        minimum = self.mean * (self.alpha - 1.0) / self.alpha
        return float(minimum * (1.0 + rng.pareto(self.alpha)))
