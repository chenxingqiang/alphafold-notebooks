"""Same-condition checks for structure-model comparisons.

A later training cutoff is not an architecture win. OpenDDE-v2's published
cutoff is 2025-06-30. The Protenix-v1 baseline and OpenDDE-v1 use 2021-09-30.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StructureModelRef:
    name: str
    parameter_count: int
    wwpdb_cutoff: str
    weights_license: str
    role: str


STRUCTURE_MODELS = {
    "protenix_base_default_v1.0.0": StructureModelRef(
        name="protenix_base_default_v1.0.0",
        parameter_count=368_480_000,
        wwpdb_cutoff="2021-09-30",
        weights_license="Apache-2.0",
        role="training_baseline",
    ),
    "opendde_v1": StructureModelRef(
        name="opendde_v1",
        parameter_count=655_791_538,
        wwpdb_cutoff="2021-09-30",
        weights_license="Apache-2.0",
        role="evaluation_candidate",
    ),
    "opendde_v2": StructureModelRef(
        name="opendde_v2",
        parameter_count=1_021_060_914,
        wwpdb_cutoff="2025-06-30",
        weights_license="OpenDDE-v2 Community License",
        role="evaluation_candidate",
    ),
}


def structure_model(name: str) -> StructureModelRef:
    try:
        return STRUCTURE_MODELS[name]
    except KeyError as exc:
        known = ", ".join(sorted(STRUCTURE_MODELS))
        raise KeyError(f"unknown structure model {name!r}; known: {known}") from exc


def same_training_cutoff(left: str, right: str) -> bool:
    return structure_model(left).wwpdb_cutoff == structure_model(right).wwpdb_cutoff


def cutoff_mismatch(left: str, right: str) -> str | None:
    """Return why two models are not a same-condition comparison, if they differ."""
    first = structure_model(left)
    second = structure_model(right)
    if first.wwpdb_cutoff == second.wwpdb_cutoff:
        return None
    return (
        f"{first.name} cutoff {first.wwpdb_cutoff} is not the same condition as "
        f"{second.name} cutoff {second.wwpdb_cutoff}"
    )
