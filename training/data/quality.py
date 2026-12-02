"""Quality weights for experimental labels and teacher distillation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from training.data.manifest import SampleRecord
from training.data.policy import PolicyError


@dataclass(frozen=True)
class SampleWeight:
    sample_id: str
    weight: float
    kind: str


def sample_loss_weight(record: SampleRecord, lambda_d: float) -> SampleWeight:
    """Return the scalar in front of this sample's structure loss.

    Experimental labels use ``quality_weight``. Distillation labels use
    ``lambda_d * clip(teacher_confidence, 0, 1) * quality_weight``. A missing
    teacher confidence is a zero weight and is counted separately from a
    confidence that is present but clips to zero.
    """
    distillation_scale = _finite_nonnegative(lambda_d, "lambda_d")
    quality_weight = _finite_nonnegative(record.quality_weight, "quality_weight")
    if record.source_type == "experimental":
        return SampleWeight(record.sample_id, quality_weight, "experimental")
    if record.teacher_confidence is None:
        return SampleWeight(record.sample_id, 0.0, "missing_confidence")
    confidence = min(1.0, max(0.0, float(record.teacher_confidence)))
    weight = distillation_scale * confidence * quality_weight
    return SampleWeight(record.sample_id, weight, "distillation")


def _finite_nonnegative(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise PolicyError(f"{name} must be finite and nonnegative")
    return number


def summarize_weights(records: list[SampleRecord], lambda_d: float) -> dict:
    weights = [sample_loss_weight(record, lambda_d) for record in records]
    missing = sum(item.kind == "missing_confidence" for item in weights)
    return {"weights": weights, "missing_confidence_count": missing}
