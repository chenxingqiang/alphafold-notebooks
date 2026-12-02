"""Plan a Protenix preprocessing run and turn one index row into a manifest record.

``prepare_argv`` builds the command line for
``scripts/prepare_training_data.py``. It does not execute it and does not
download structures. Output paths must stay outside this git repository.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from training.data.manifest import ManifestError, SampleRecord
from training.data.policy import validate_sample
from training.errors import ConfigError

REQUIRED_INDEX_COLUMNS = (
    "type",
    "pdb_id",
    "cluster_id",
    "entity_1_id",
    "chain_1_id",
    "mol_1_type",
    "cluster_1_id",
    "entity_2_id",
    "chain_2_id",
    "mol_2_type",
    "cluster_2_id",
)

SCRIPT = Path("scripts/prepare_training_data.py")


def prepare_argv(
    *,
    checkout: Path,
    input_path: Path,
    output_csv: Path,
    bio_output_dir: Path,
    repo_root: Path,
    cluster_file: Path | None = None,
    distillation: bool = False,
    n_cpu: int = 1,
) -> list[str]:
    """Return the argv for the pinned preprocessing script."""
    if n_cpu < 1:
        raise ConfigError("n_cpu must be positive")
    for path in (output_csv, bio_output_dir):
        assert_outside_repository(path, repo_root)
    script = checkout / SCRIPT
    argv = [
        "python3",
        str(script),
        "-i",
        str(input_path),
        "-o",
        str(output_csv),
        "-b",
        str(bio_output_dir),
        "-n",
        str(n_cpu),
    ]
    if cluster_file is not None:
        argv.extend(["-c", str(cluster_file)])
    if distillation:
        argv.append("-d")
    return argv


def assert_outside_repository(path: Path, repo_root: Path) -> None:
    """Refuse outputs that would land inside the git tree."""
    resolved = path if path.is_absolute() else (Path.cwd() / path)
    resolved = resolved.resolve()
    root = repo_root.resolve()
    if resolved == root or root in resolved.parents:
        raise ConfigError(f"{path} is inside the git repository")


def index_row_to_record(
    row: Mapping[str, str],
    *,
    dataset_version: str,
    license_id: str,
    structure_path: str,
    source_type: str = "experimental",
    database: str = "PDB",
    teacher_model: str | None = None,
    teacher_version: str | None = None,
    teacher_confidence: float | None = None,
    msa_version: str | None = None,
    template_version: str | None = None,
) -> SampleRecord:
    """Map one Protenix indices CSV row onto a ``SampleRecord``.

    Upstream marks ``release_date`` optional. This manifest requires it,
    because the split rules use publication time. A resolution of -1 means
    the value is unknown and is stored as ``None``.
    """
    missing = [column for column in REQUIRED_INDEX_COLUMNS if column not in row]
    if missing:
        raise ManifestError(f"index row missing {missing}")
    row_type = row["type"]
    if row_type not in {"chain", "interface"}:
        raise ManifestError(f"index type {row_type!r} must be chain or interface")
    if row_type == "interface" and not str(row["chain_2_id"]).strip():
        raise ManifestError("interface rows require chain_2_id")
    release_date = str(row.get("release_date") or "").strip()
    if not release_date:
        raise ManifestError("release_date is required")
    pdb_id = str(row["pdb_id"])
    assembly_id = str(row.get("assembly_id") or "1")
    chain_2 = str(row["chain_2_id"]).strip()
    sample_id = f"{pdb_id}_{assembly_id}_{row_type}_{row['chain_1_id']}"
    if chain_2:
        sample_id = f"{sample_id}_{chain_2}"
    record = SampleRecord(
        sample_id=sample_id,
        source_type=source_type,
        database=database,
        release_date=release_date,
        structure_format="mmcif",
        structure_path=structure_path,
        assembly_id=assembly_id,
        sequence_hash="",
        sequence_cluster_id=str(row["cluster_id"]),
        structure_cluster_id=str(row["cluster_1_id"]),
        structure_group_id=f"{pdb_id}_{assembly_id}",
        msa_path=None,
        template_path=None,
        msa_version=msa_version,
        template_version=template_version,
        resolution=_resolution(row.get("resolution")),
        teacher_confidence=teacher_confidence,
        quality_weight=1.0,
        teacher_model=teacher_model,
        teacher_version=teacher_version,
        license_id=license_id,
        split=None,
        dataset_version=dataset_version,
    )
    validate_sample(record)
    return record


def _resolution(value: object) -> float | None:
    if value is None or str(value).strip() in {"", "-1", "-1.0"}:
        return None
    return float(str(value))
