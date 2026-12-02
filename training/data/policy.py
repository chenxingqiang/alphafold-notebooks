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
APPROVED_BASELINE = "protenix_base_default_v1.0.0"
# Same parameter count as the baseline, with a 2025-06-30 wwPDB cutoff.
DATA_REFRESH_MODEL = "protenix_base_20250630_v1.0.0"


class PolicyError(ValueError):
    """A sample or weight source violates the training policy."""


def canonicalize_model_name(name: str) -> str:
    """Fold case, spaces, and underscores so policy checks share one key."""
    lowered = name.strip().lower().replace("_", "-")
    lowered = re.sub(r"\s+", "-", lowered)
    lowered = re.sub(r"-+", "-", lowered)
    return lowered


def _tokens(name: str) -> list[str]:
    """Every path component, plus the stem of each component."""
    tokens: list[str] = []
    for part in (name, *Path(name).parts):
        if part in {"", ".", "/", "\\"}:
            continue
        tokens.append(canonicalize_model_name(part))
        stem = Path(part).stem
        if stem and stem != part:
            tokens.append(canonicalize_model_name(stem))
    return tokens


def _matches_name(token: str, identity: str) -> bool:
    canonical = canonicalize_model_name(identity)
    return (
        token == canonical
        or token.startswith(canonical + "-")
        or token.startswith(canonical + ".")
    )


def is_forbidden_model_name(name: str) -> bool:
    """True for AlphaFold 3 and Protenix-v2, including version suffixes and path parts."""
    return any(
        _matches_name(token, forbidden)
        for token in _tokens(name)
        for forbidden in FORBIDDEN_MODEL_NAMES
    )


def is_data_refresh_model(name: str) -> bool:
    return any(_matches_name(token, DATA_REFRESH_MODEL) for token in _tokens(name))


def is_approved_baseline(name: str) -> bool:
    return canonicalize_model_name(name) == canonicalize_model_name(APPROVED_BASELINE)


# Released filenames from OpenDDE docs/supported_models.md. Identity is the
# leaf name. A parent directory is not evidence, and a renamed ``model.pt``
# is not opened: these checkpoints are pickled state dicts.
OPENDDE_CHECKPOINT_STEMS = frozenset(
    {
        "opendde",
        "opendde-abag",
        "opendde-v2",
        "opendde-v2-co",
    }
)


def is_opendde_weight(name: str) -> bool:
    """True when the checkpoint filename is a released OpenDDE weight."""
    stem = canonicalize_model_name(Path(name).stem)
    return stem in OPENDDE_CHECKPOINT_STEMS or stem.startswith("opendde-v2-")


def validate_weight_source(name: str) -> None:
    """Reject weights that must not initialize the Protenix baseline."""
    if is_forbidden_model_name(name):
        raise PolicyError(
            f"forbidden weight source {name!r}: AlphaFold 3 outputs and "
            "Protenix-v2 weights cannot initialize or teach this model"
        )
    if is_data_refresh_model(name):
        raise PolicyError(
            f"{name!r} is the 2025-06-30 data refresh, not the 2021-09-30 baseline"
        )
    if is_opendde_weight(name):
        raise PolicyError(
            f"{name!r} is an OpenDDE checkpoint, not a Protenix initialization "
            "source. opendde_v2 weights stay under the OpenDDE-v2 Community License"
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
