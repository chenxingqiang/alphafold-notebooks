"""Shared step contract for structure backends.

Protenix returns predictions and labels from ``forward``. The loss is a
separate call. ``TrainStepResult`` carries that pair instead of expecting
``outputs["loss"]`` from ``model(**batch)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class BackendNotImplemented(NotImplementedError):
    """The named backend has no native structure-training step in this release."""


@dataclass
class StructureBatch:
    input_feature_dict: dict[str, Any]
    label_full_dict: dict[str, Any]
    label_dict: dict[str, Any]
    symmetric_permutation: Any = None


@dataclass
class TrainStepResult:
    """Logged step result.

    ``loss`` is a Python float. This release has no backward pass; WP2's
    trainer keeps the autograd tensor at the call site that invokes the optimizer.
    """

    loss: float
    loss_components: dict[str, float]
    label_dict: dict[str, Any]
    log_dict: dict[str, Any]


def build_train_step_kwargs(batch: StructureBatch, step: int) -> dict[str, Any]:
    """Keyword arguments for ``Protenix.forward`` in train mode.

    ``mode`` here is the Protenix forward mode. The config modes
    ``pretrain``, ``continue_pretrain``, and ``finetune`` are not forwarded.
    ``mc_dropout_apply_rate=0`` matches ``runner/train.py`` for training.
    """
    return {
        "input_feature_dict": batch.input_feature_dict,
        "label_full_dict": batch.label_full_dict,
        "label_dict": batch.label_dict,
        "mode": "train",
        "current_step": step,
        "symmetric_permutation": batch.symmetric_permutation,
        "mc_dropout_apply_rate": 0,
    }
