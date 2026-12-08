"""Deterministic mixture of experimental and distillation records.

The fraction is an experiment setting. This sampler does not fetch structures.
"""

from __future__ import annotations

import math
import random

from training.data.manifest import SampleRecord
from training.data.policy import PolicyError
from training.data.quality import sample_loss_weight


def sample_mixture(
    records: list[SampleRecord],
    *,
    experimental_fraction: float,
    count: int,
    seed: int,
) -> list[SampleRecord]:
    """Draw ``count`` records. Each draw uses the experimental pool with the given probability."""
    if count < 0:
        raise PolicyError("count must be non-negative")
    if not 0.0 <= experimental_fraction <= 1.0:
        raise PolicyError("experimental_fraction must be in [0, 1]")
    experimental = [record for record in records if record.source_type == "experimental"]
    distilled = [record for record in records if record.source_type == "distillation"]
    if count and not experimental and not distilled:
        raise PolicyError("mixture sampling requires experimental or distillation records")
    rng = random.Random(seed)
    drawn: list[SampleRecord] = []
    for _ in range(count):
        use_experimental = rng.random() < experimental_fraction
        pool = _pool(use_experimental, experimental, distilled)
        drawn.append(pool[rng.randrange(len(pool))])
    return drawn


def sampling_group(record: SampleRecord) -> str:
    """Bucket a record for quality-aware draws.

    High-confidence distillation stays at the same multiplier as experimental
    data. Lower confidence is downweighted. A record with zero loss weight,
    including missing or zero teacher confidence, is not drawn.
    """
    if record.source_type == "experimental":
        return "experimental"
    if record.source_type != "distillation":
        raise PolicyError(
            f"source_type {record.source_type!r} must be experimental or distillation"
        )
    if record.teacher_confidence is None:
        return "missing_confidence"
    confidence = float(record.teacher_confidence)
    if not math.isfinite(confidence):
        raise PolicyError("teacher_confidence must be finite")
    if confidence >= 0.8:
        return "distillation_high"
    if confidence >= 0.5:
        return "distillation_mid"
    return "distillation_low"


DEFAULT_GROUP_MULTIPLIERS = {
    "experimental": 1.0,
    "distillation_high": 1.0,
    "distillation_mid": 0.5,
    "distillation_low": 0.1,
    "missing_confidence": 0.0,
}


def sample_quality_weighted(
    records: list[SampleRecord],
    *,
    count: int,
    seed: int,
    multipliers: dict[str, float] | None = None,
) -> list[SampleRecord]:
    """Draw with replacement using group multipliers.

    The multipliers are the experiment. They are not a claim that one ratio
    is best. A group with multiplier 0, or a record whose loss weight is 0,
    is never drawn.
    """
    if count < 0:
        raise PolicyError("count must be non-negative")
    if count == 0:
        return []
    population = list(records)
    scale = dict(DEFAULT_GROUP_MULTIPLIERS)
    if multipliers:
        for name, value in multipliers.items():
            if name not in scale:
                raise PolicyError(f"unknown sampling group {name!r}")
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise PolicyError(f"multiplier for {name} must be finite and nonnegative")
            scale[name] = number
    weights = [_sampling_weight(record, scale) for record in population]
    if not population or sum(weights) <= 0:
        raise PolicyError("quality-weighted sampling requires a positive total weight")
    rng = random.Random(seed)
    return rng.choices(population, weights=weights, k=count)


def _sampling_weight(record: SampleRecord, scale: dict[str, float]) -> float:
    group = sampling_group(record)
    loss = sample_loss_weight(record, lambda_d=1.0)
    if not math.isfinite(loss.weight):
        raise PolicyError(f"loss weight for {record.sample_id} must be finite")
    if loss.weight == 0:
        return 0.0
    return scale[group] * float(record.quality_weight)


def nested_data_fraction(
    records: list[SampleRecord],
    fraction: float,
    *,
    seed: int,
) -> list[SampleRecord]:
    """Return a deterministic prefix of structure groups from one shuffle.

    ``fraction`` counts ``structure_group_id`` groups, not individual chains.
    A prefix never keeps one chain of a complex and drops another. The same
    seed makes 25% a subset of 50%, and 50% a subset of 100%. This does not
    train a model.
    """
    number = float(fraction)
    if not math.isfinite(number) or number <= 0 or number > 1:
        raise PolicyError("fraction must be finite and in (0, 1]")
    population = list(records)
    order, groups = _groups_in_input_order(population)
    random.Random(seed).shuffle(order)
    if number == 1 or not order:
        chosen = order
    else:
        size = max(1, int(len(order) * number))
        chosen = order[:size]
    return [record for group_id in chosen for record in groups[group_id]]


def _groups_in_input_order(
    records: list[SampleRecord],
) -> tuple[list[str], dict[str, list[SampleRecord]]]:
    groups: dict[str, list[SampleRecord]] = {}
    order: list[str] = []
    for record in records:
        group_id = record.structure_group_id
        if group_id not in groups:
            groups[group_id] = []
            order.append(group_id)
        groups[group_id].append(record)
    return order, groups


def _pool(
    use_experimental: bool,
    experimental: list[SampleRecord],
    distilled: list[SampleRecord],
) -> list[SampleRecord]:
    if use_experimental and experimental:
        return experimental
    if not use_experimental and distilled:
        return distilled
    fallback = experimental or distilled
    if not fallback:
        raise PolicyError("mixture sampling requires experimental or distillation records")
    return fallback
