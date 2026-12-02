"""JSONL sample manifest for structure training."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


class ManifestError(ValueError):
    """A sample document does not match the manifest schema."""


_NESTED_TOP = {
    "sample_id",
    "source",
    "structure",
    "sequence",
    "structure_group_id",
    "features",
    "quality",
    "provenance",
    "split",
    "dataset_version",
}
_SOURCE_FIELDS = {"type", "database", "release_date"}
_STRUCTURE_FIELDS = {"format", "path", "assembly_id"}
_SEQUENCE_FIELDS = {"hash", "cluster_id", "structure_cluster_id"}
_FEATURE_FIELDS = {"msa", "template", "msa_version", "template_version"}
_QUALITY_FIELDS = {"resolution", "confidence", "quality_weight"}
_PROVENANCE_FIELDS = {
    "teacher",
    "teacher_version",
    "teacher_confidence",
    "license_id",
    "license",
}


@dataclass(frozen=True)
class SampleRecord:
    """Metadata for one structure-training sample.

    Structure files and MSA caches stay outside the git tree. This record is
    the index and audit row that points at them.
    """

    sample_id: str
    source_type: str
    database: str
    release_date: str
    structure_format: str
    structure_path: str
    assembly_id: str | None
    sequence_hash: str
    sequence_cluster_id: str
    structure_cluster_id: str
    structure_group_id: str
    msa_path: str | None
    template_path: str | None
    msa_version: str | None
    template_version: str | None
    resolution: float | None
    teacher_confidence: float | None
    quality_weight: float
    teacher_model: str | None
    teacher_version: str | None
    license_id: str | None
    split: str | None
    dataset_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source": {
                "type": self.source_type,
                "database": self.database,
                "release_date": self.release_date,
            },
            "structure": {
                "format": self.structure_format,
                "path": self.structure_path,
                "assembly_id": self.assembly_id,
            },
            "sequence": {
                "hash": self.sequence_hash,
                "cluster_id": self.sequence_cluster_id,
                "structure_cluster_id": self.structure_cluster_id,
            },
            "structure_group_id": self.structure_group_id,
            "features": {
                "msa": self.msa_path,
                "template": self.template_path,
                "msa_version": self.msa_version,
                "template_version": self.template_version,
            },
            "quality": {
                "resolution": self.resolution,
                "confidence": self.teacher_confidence,
                "quality_weight": self.quality_weight,
            },
            "provenance": {
                "teacher": self.teacher_model,
                "teacher_version": self.teacher_version,
                "license_id": self.license_id,
            },
            "split": self.split,
            "dataset_version": self.dataset_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SampleRecord":
        if "source" in data and isinstance(data["source"], dict):
            return cls._from_nested(data)
        expected = {field for field in cls.__dataclass_fields__}
        unknown = set(data) - expected
        if unknown:
            raise ManifestError(f"unknown sample fields: {sorted(unknown)}")
        missing = expected - set(data)
        if missing:
            raise ManifestError(f"missing sample fields: {sorted(missing)}")
        return cls(**dict(data))

    @classmethod
    def _from_nested(cls, data: Mapping[str, Any]) -> "SampleRecord":
        _reject_unknown(data, _NESTED_TOP, "sample")
        source = _mapping(_need(data, "source", "sample"), "source")
        structure = _mapping(_need(data, "structure", "sample"), "structure")
        sequence = _mapping(_need(data, "sequence", "sample"), "sequence")
        features = _optional_mapping(data, "features", _FEATURE_FIELDS)
        quality = _optional_mapping(data, "quality", _QUALITY_FIELDS)
        provenance = _optional_mapping(data, "provenance", _PROVENANCE_FIELDS)
        _reject_unknown(source, _SOURCE_FIELDS, "source")
        _reject_unknown(structure, _STRUCTURE_FIELDS, "structure")
        _reject_unknown(sequence, _SEQUENCE_FIELDS, "sequence")
        if "teacher_confidence" in provenance:
            confidence = provenance["teacher_confidence"]
        else:
            confidence = quality.get("confidence")
        license_id = provenance.get("license_id", provenance.get("license"))
        return cls(
            sample_id=_need(data, "sample_id", "sample"),
            source_type=_need(source, "type", "source"),
            database=_need(source, "database", "source"),
            release_date=_need(source, "release_date", "source"),
            structure_format=_need(structure, "format", "structure"),
            structure_path=_need(structure, "path", "structure"),
            assembly_id=structure.get("assembly_id"),
            sequence_hash=_need(sequence, "hash", "sequence"),
            sequence_cluster_id=_need(sequence, "cluster_id", "sequence"),
            structure_cluster_id=_need(sequence, "structure_cluster_id", "sequence"),
            structure_group_id=_need(data, "structure_group_id", "sample"),
            msa_path=features.get("msa"),
            template_path=features.get("template"),
            msa_version=features.get("msa_version"),
            template_version=features.get("template_version"),
            resolution=quality.get("resolution"),
            teacher_confidence=confidence,
            quality_weight=quality.get("quality_weight", 1.0),
            teacher_model=provenance.get("teacher"),
            teacher_version=provenance.get("teacher_version"),
            license_id=license_id,
            split=data.get("split"),
            dataset_version=_need(data, "dataset_version", "sample"),
        )


def require_unique_sample_ids(records: Iterable[SampleRecord]) -> None:
    """Reject a manifest whose rows would overwrite each other."""
    seen: set[str] = set()
    for record in records:
        if record.sample_id in seen:
            raise ManifestError(f"duplicate sample_id {record.sample_id}")
        seen.add(record.sample_id)


def write_jsonl(path: str | Path, records: Iterable[SampleRecord]) -> None:
    """Write one canonical JSON object per line, replacing the file atomically."""
    materialized = list(records)
    require_unique_sample_ids(materialized)
    destination = Path(path)
    if destination.is_symlink():
        raise ManifestError(f"{destination} is a symlink")
    lines = [
        json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":"))
        for record in materialized
    ]
    text = "\n".join(lines) + ("\n" if lines else "")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def read_jsonl(path: str | Path) -> list[SampleRecord]:
    """Read a JSONL manifest."""
    records: list[SampleRecord] = []
    text = Path(path).read_text(encoding="utf-8")
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"line {line_number}: {exc}") from exc
        try:
            record = SampleRecord.from_dict(payload)
        except ManifestError as exc:
            raise ManifestError(f"line {line_number}: {exc}") from exc
        records.append(record)
    require_unique_sample_ids(records)
    return records


def _need(data: Mapping[str, Any], key: str, owner: str) -> Any:
    if key not in data:
        raise ManifestError(f"missing {owner}.{key}")
    return data[key]


def _mapping(value: Any, owner: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{owner} must be an object")
    return value


def _optional_mapping(
    data: Mapping[str, Any],
    key: str,
    allowed: set[str],
) -> Mapping[str, Any]:
    if key not in data or data[key] is None:
        return {}
    value = _mapping(data[key], key)
    _reject_unknown(value, allowed, key)
    return value


def _reject_unknown(data: Mapping[str, Any], allowed: set[str], owner: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ManifestError(f"unknown {owner} fields: {sorted(unknown)}")
