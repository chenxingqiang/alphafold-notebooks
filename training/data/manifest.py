"""JSONL sample manifest for structure training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


class ManifestError(ValueError):
    """A sample document does not match the manifest schema."""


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
        source = data["source"]
        structure = data["structure"]
        sequence = data["sequence"]
        features = data.get("features") or {}
        quality = data.get("quality") or {}
        provenance = data.get("provenance") or {}
        if "teacher_confidence" in provenance:
            confidence = provenance["teacher_confidence"]
        else:
            confidence = quality.get("confidence")
        license_id = provenance.get("license_id", provenance.get("license"))
        return cls(
            sample_id=data["sample_id"],
            source_type=source["type"],
            database=source["database"],
            release_date=source["release_date"],
            structure_format=structure["format"],
            structure_path=structure["path"],
            assembly_id=structure.get("assembly_id"),
            sequence_hash=sequence["hash"],
            sequence_cluster_id=sequence["cluster_id"],
            structure_cluster_id=sequence["structure_cluster_id"],
            structure_group_id=data["structure_group_id"],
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
            dataset_version=data["dataset_version"],
        )


def write_jsonl(path: str | Path, records: Iterable[SampleRecord]) -> None:
    """Write one canonical JSON object per line."""
    destination = Path(path)
    lines = [
        json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":"))
        for record in records
    ]
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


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
        records.append(SampleRecord.from_dict(payload))
    return records
