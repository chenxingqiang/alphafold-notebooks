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
