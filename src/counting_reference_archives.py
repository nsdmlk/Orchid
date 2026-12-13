"""Normalized history and learner records for the saved Cliff-Trap experiments."""

from dataclasses import dataclass

from src.counting_reference import CliffTrapMechanics


@dataclass(frozen=True)
class History:
    source: str
    history_id: str
    endpoint: str
    is_final: bool
    arm: str
    k: int
    n: int
    mechanics: CliffTrapMechanics
    loss_distribution: str
    dataset_sha256: str | None = None


@dataclass(frozen=True)
class LearnerEvaluation:
    history_id: str
    endpoint: str
    evaluation_probability: float
    run_id: str
    loss: str
    start_action: int
    start_correct: bool
    start_action_regret: float
    policy_value_loss: float
    start_confidence: float
    mode: str | None = None


@dataclass(frozen=True)
class Archive:
    histories: list[History]
    learners: list[LearnerEvaluation]
