"""Argv for the phase-1 DDP launch.

Building the command is local and testable. Executing it needs the target
8×A800 host, the Protenix runtime, and a real manifest. This module does not
call ``torchrun``.
"""

from __future__ import annotations

from training.configs.schema import TrainingConfig
from training.errors import ConfigError


def distributed_launch_argv(config: TrainingConfig, entrypoint: str = "training.engine.launch") -> list[str]:
    """Return the ``torchrun`` argv described by a validated training config."""
    if config.distributed_strategy != "ddp":
        raise ConfigError("this release launches distributed_strategy ddp only")
    if config.num_gpus < 1:
        raise ConfigError("num_gpus must be positive")
    return [
        "torchrun",
        "--nproc_per_node",
        str(config.num_gpus),
        "--nnodes",
        "1",
        "-m",
        entrypoint,
        "--mode",
        config.mode,
        "--model-name",
        config.model_name,
        "--crop-size",
        str(config.crop_size),
        "--precision",
        config.precision,
        "--strategy",
        config.strategy,
    ]
