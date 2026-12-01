"""Source, teacher, and weight-license checks."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from training.data.manifest import SampleRecord

# Canonical names. Callers may pass spaces, underscores, or mixed case.
FORBIDDEN_MODEL_NAMES = frozenset(
    {
        "alphafold3",
        "alphafold-3",
        "af3",
        "protenix-v2",
        "protenixv2",
    }
)


class PolicyError(ValueError):
    """A sample or weight source violates the training policy."""


def canonicalize_model_name(name: str) -> str:
    """Fold case, spaces, and underscores so policy checks share one key."""
    lowered = name.strip().lower().replace("_", "-")
    lowered = re.sub(r"\s+", "-", lowered)
    lowered = re.sub(r"-+", "-", lowered)
    return lowered


def _name_candidates(name: str) -> set[str]:
    path = Path(name)
    return {
        canonicalize_model_name(name),
        canonicalize_model_name(path.name),
        canonicalize_model_name(path.stem),
    }


def is_forbidden_model_name(name: str) -> bool:
    return bool(_name_candidates(name) & FORBIDDEN_MODEL_NAMES)


def validate_weight_source(name: str) -> None:
    """Reject AlphaFold 3 and Protenix-v2 weights as init or teacher sources."""
    if is_forbidden_model_name(name):
        raise PolicyError(
            f"forbidden weight source {name!r}: AlphaFold 3 outputs and "
            "Protenix-v2 weights cannot initialize or teach this model"
        )


def validate_sample(record: SampleRecord) -> None:
    """Accept a sample only when its source, teacher, and license are complete."""
    if record.source_type not in {"experimental", "distillation"}:
        raise PolicyError(
            f"source_type {record.source_type!r} must be experimental or distillation"
        )
    if not re.fullmatch(r"D\d+", record.dataset_version or ""):
        raise PolicyError("dataset_version must look like D0 or D1")
    try:
        date.fromisoformat(record.release_date)
    except ValueError as exc:
        raise PolicyError(f"release_date {record.release_date!r} is not ISO") from exc
    if not record.sequence_cluster_id or not record.structure_group_id:
        raise PolicyError("sequence_cluster_id and structure_group_id are required")
    if not record.license_id:
        raise PolicyError("license_id is required")

    teacher_present = (
        bool(record.teacher_model)
        or bool(record.teacher_version)
        or record.teacher_confidence is not None
    )
    if record.source_type == "experimental":
        if teacher_present:
            raise PolicyError("experimental samples record no teacher")
        return

    if not record.teacher_model:
        raise PolicyError("teacher_model is required for distillation")
    if not record.teacher_version:
        raise PolicyError("teacher_version is required for distillation")
    if record.teacher_confidence is None:
        raise PolicyError("teacher_confidence is required for distillation")
    if is_forbidden_model_name(record.teacher_model):
        raise PolicyError(f"forbidden teacher {record.teacher_model}")
