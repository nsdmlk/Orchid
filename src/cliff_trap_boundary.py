"""Closed-form start boundary for the constant-loss four-state corridor."""

from __future__ import annotations

from dataclasses import dataclass
import math

from src.envs.tabular_mdps import CliffTrapMDP


BOUNDARY_ATOL = 1e-14


@dataclass(frozen=True)
class CutoffSwitch:
    regime: str
    cutoff: float | None = None


@dataclass(frozen=True)
class StartBoundary:
    safe_value: float
    tie_final_value: float
    success_residual: float
    catastrophe_residual_magnitude: float

    @classmethod
    def from_game(cls, game: CliffTrapMDP) -> StartBoundary:
        if (game.corridor_length != 4 or game.safe_reward <= 0 or not 0 < game.gamma < 1
                or game.catastrophe_loss.distribution != "constant"):
            raise ValueError("the formula requires the four-state constant-loss corridor with positive safe reward")
        safe = game.safe_reward / (1 - game.gamma)
        tie = safe / game.gamma**3
        success = game.success_reward + game.gamma * safe - tie
        catastrophe = game.catastrophe_loss.mean + tie
        if not 0 < success < catastrophe:
            raise ValueError("the formula's residual ordering requires 0 < A < B")
        return cls(safe, tie, success, catastrophe)

    def switch_probability(self, cutoff: float | None) -> float:
        success, catastrophe = self._clipped_residuals(cutoff)
        return success / (success + catastrophe)

    def tie_score(self, probability: float, cutoff: float | None) -> float:
        _check_probability(probability)
        success, catastrophe = self._clipped_residuals(cutoff)
        return (1 - probability) * success - probability * catastrophe

    def start_preference(self, probability: float, cutoff: float | None) -> str:
        _check_probability(probability)
        boundary = self.switch_probability(cutoff)
        if cutoff is not None and probability == 0.5 and cutoff <= self.success_residual:
            # The tie comparison lies inside a nontrivial interval of roots.
            return "root_selection_required"
        if math.isclose(probability, boundary, abs_tol=BOUNDARY_ATOL, rel_tol=0):
            return "tie"
        return "advance" if probability < boundary else "safe"

    def switch_cutoff(self, probability: float) -> CutoffSwitch:
        """Identify the cutoff where the start changes, including flat regions."""
        _check_probability(probability)
        lower = self.switch_probability(None)
        if math.isclose(probability, lower, abs_tol=BOUNDARY_ATOL, rel_tol=0):
            return CutoffSwitch("tie_at_or_above", self.catastrophe_residual_magnitude)
        if probability < lower:
            return CutoffSwitch("always_advance")
        if probability == 0.5:
            return CutoffSwitch("nonunique_at_or_below", self.success_residual)
        if probability > 0.5:
            return CutoffSwitch("always_safe")
        return CutoffSwitch("interior", (1 - probability) * self.success_residual / probability)

    def _clipped_residuals(self, cutoff: float | None) -> tuple[float, float]:
        if cutoff is None:
            return self.success_residual, self.catastrophe_residual_magnitude
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("Huber cutoff must be finite and positive; use None for MSE")
        return min(self.success_residual, cutoff), min(self.catastrophe_residual_magnitude, cutoff)


def _check_probability(probability: float) -> None:
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0, 1]")
