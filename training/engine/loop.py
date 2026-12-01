"""Step loop for a structure backend.

The loop counts steps and decides when a checkpoint is due. It does not
construct Protenix or talk to NCCL. A resumed run continues from the stored
``global_step``. Loading pretrained weights starts again at step 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from training.backends.base import StructureBatch, TrainStepResult
from training.engine.checkpoint import read_training_state
from training.errors import ConfigError


@dataclass(frozen=True)
class StepLog:
    step: int
    loss: float


def initial_step(purpose: str, checkpoint_dir: str | Path | None = None) -> int:
    """Return the next forward ``current_step``.

    ``initialize_from_pretrained`` resets the counter. ``resume_training``
    reads ``training_state.json`` and continues after the saved step.
    """
    if purpose == "initialize_from_pretrained":
        return 0
    if purpose == "resume_training":
        if checkpoint_dir is None:
            raise ConfigError("resume_training requires a checkpoint directory")
        saved = read_training_state(checkpoint_dir)["global_step"]
        if not isinstance(saved, int) or saved < 0:
            raise ConfigError("training_state.global_step must be a non-negative integer")
        return saved
    raise ConfigError(f"unknown checkpoint purpose {purpose!r}")


def run_steps(
    backend: Any,
    batches: Iterable[StructureBatch],
    *,
    start_step: int = 0,
    max_steps: int,
    checkpoint_interval: int | None = None,
    on_checkpoint: Callable[[int, TrainStepResult], None] | None = None,
) -> list[StepLog]:
    """Run up to ``max_steps`` backend steps, starting at ``start_step``.

    ``current_step`` passed into the backend is the step about to execute.
    A checkpoint callback fires after a step when the completed count is a
    multiple of ``checkpoint_interval``.
    """
    if start_step < 0 or max_steps < 0:
        raise ConfigError("start_step and max_steps must be non-negative")
    if checkpoint_interval is not None and checkpoint_interval <= 0:
        raise ConfigError("checkpoint_interval must be positive")
    logs: list[StepLog] = []
    step = start_step
    for batch in batches:
        if len(logs) >= max_steps:
            break
        result = backend.training_step(batch, step)
        logs.append(StepLog(step=step, loss=float(result.loss)))
        completed = step + 1
        if (
            checkpoint_interval is not None
            and on_checkpoint is not None
            and completed % checkpoint_interval == 0
        ):
            on_checkpoint(completed, result)
        step = completed
    return logs


def losses(logs: Sequence[StepLog]) -> list[float]:
    return [item.loss for item in logs]
