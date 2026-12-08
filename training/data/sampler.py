"""Deterministic mixture of experimental and distillation records.

The fraction is an experiment setting. This sampler does not fetch structures.
"""

from __future__ import annotations

import random

from training.data.manifest import SampleRecord
from training.data.policy import PolicyError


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
    data. Lower confidence is downweighted. Missing confidence is not drawn.
    """
    if record.source_type == "experimental":
        return "experimental"
    if record.teacher_confidence is None:
        return "missing_confidence"
    confidence = float(record.teacher_confidence)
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
    is best. A group with multiplier 0 is never drawn.
    """
    if count < 0:
        raise PolicyError("count must be non-negative")
    if count == 0:
        return []
    scale = dict(DEFAULT_GROUP_MULTIPLIERS)
    if multipliers:
        for name, value in multipliers.items():
            if name not in scale:
                raise PolicyError(f"unknown sampling group {name!r}")
            if value < 0 or value != value:
                raise PolicyError(f"multiplier for {name} must be finite and nonnegative")
            scale[name] = float(value)
    weights = [scale[sampling_group(record)] * float(record.quality_weight) for record in records]
    if not records or sum(weights) <= 0:
        raise PolicyError("quality-weighted sampling requires a positive total weight")
    rng = random.Random(seed)
    return rng.choices(records, weights=weights, k=count)


def nested_data_fraction(
    records: list[SampleRecord],
    fraction: float,
    *,
    seed: int,
) -> list[SampleRecord]:
    """Return a deterministic prefix of one shuffled order.

    The same seed makes 5% a subset of 10%, and 10% a subset of 100%.
    This is the fixed-model data-fraction axis. It does not train a model.
    """
    if fraction <= 0 or fraction > 1:
        raise PolicyError("fraction must be in (0, 1]")
    ordered = list(records)
    random.Random(seed).shuffle(ordered)
    if fraction == 1:
        return ordered
    size = max(1, int(len(ordered) * fraction))
    return ordered[:size]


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
