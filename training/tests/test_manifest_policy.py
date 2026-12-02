"""Manifest schema and source / license policy."""

import json

import pytest

from training.data.manifest import ManifestError, SampleRecord, read_jsonl, write_jsonl
from training.data.policy import PolicyError, validate_sample, validate_weight_source
from training.tests.support import make_record

NESTED = {
    "sample_id": "pdb_7xyz_chain_A",
    "source": {"type": "experimental", "database": "PDB", "release_date": "2020-01-15"},
    "structure": {"format": "mmcif", "path": "structures/7xyz.cif", "assembly_id": "1"},
    "sequence": {
        "hash": "sha256:abc",
        "cluster_id": "cluster_001",
        "structure_cluster_id": "struct_001",
    },
    "structure_group_id": "7xyz",
    "features": {
        "msa": "msa/7xyz.a3m",
        "template": "templates/7xyz",
        "msa_version": "msa_v1",
        "template_version": "template_v1",
    },
    "quality": {"resolution": 2.1, "confidence": None, "quality_weight": 1.0},
    "provenance": {
        "teacher": None,
        "teacher_version": None,
        "license_id": "PDB-CC0",
    },
    "split": None,
    "dataset_version": "D1",
}


def test_nested_document_round_trips_to_the_record():
    record = SampleRecord.from_dict(NESTED)
    assert record.sample_id == "pdb_7xyz_chain_A"
    assert record.source_type == "experimental"
    assert record.sequence_cluster_id == "cluster_001"
    assert record.teacher_model is None
    assert record.license_id == "PDB-CC0"
    validate_sample(record)


def test_jsonl_round_trip(tmp_path):
    original = make_record(sample_id="one")
    other = make_record(sample_id="two", release_date="2021-09-30")
    path = tmp_path / "samples.jsonl"
    write_jsonl(path, [original, other])
    assert read_jsonl(path) == [original, other]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["sample_id"] == "one"


def test_experimental_sample_with_a_teacher_is_rejected():
    record = make_record(teacher_model="openfold", teacher_version="1")
    with pytest.raises(PolicyError, match="experimental"):
        validate_sample(record)


def test_distillation_requires_teacher_version_confidence_and_license():
    base = dict(
        source_type="distillation",
        database="AFDB",
        teacher_model="openfold",
        teacher_version="v2",
        teacher_confidence=0.8,
        license_id="afdb-recorded",
    )
    validate_sample(make_record(**base))
    for field in ("teacher_model", "teacher_version", "teacher_confidence", "license_id"):
        kwargs = dict(base)
        kwargs[field] = None
        with pytest.raises(PolicyError, match=field):
            validate_sample(make_record(**kwargs))


@pytest.mark.parametrize(
    "teacher",
    ["alphafold3", "AlphaFold 3", "af3", "protenix-v2", "protenix_v2", "Protenix v2"],
)
def test_forbidden_teachers_are_rejected(teacher):
    record = make_record(
        source_type="distillation",
        database="distill",
        teacher_model=teacher,
        teacher_version="x",
        teacher_confidence=0.5,
        license_id="recorded",
    )
    with pytest.raises(PolicyError, match="forbidden"):
        validate_sample(record)


def test_weight_source_policy_matches_the_model_card():
    validate_weight_source("protenix_base_default_v1.0.0")
    with pytest.raises(PolicyError, match="forbidden"):
        validate_weight_source("protenix-v2")
    with pytest.raises(PolicyError, match="forbidden"):
        validate_weight_source("checkpoints/protenix_v2.pt")
    with pytest.raises(PolicyError, match="forbidden"):
        validate_weight_source("alphafold3")
    with pytest.raises(PolicyError, match="forbidden"):
        validate_weight_source("runs/protenix-v2/pretrained.pt")
    with pytest.raises(PolicyError, match="forbidden"):
        validate_sample(
            make_record(
                source_type="distillation",
                database="distill",
                teacher_model="AlphaFold3-v3.0.4",
                teacher_version="v3.0.4",
                teacher_confidence=0.4,
                license_id="recorded",
            )
        )
    with pytest.raises(PolicyError, match="2025-06-30"):
        validate_weight_source("protenix_base_20250630_v1.0.0")
    with pytest.raises(PolicyError, match="OpenDDE"):
        validate_weight_source("checkpoints/opendde_v2.pt")
    with pytest.raises(PolicyError, match="OpenDDE"):
        validate_weight_source("opendde_v2_co.pt")
    validate_weight_source("benchmarks/opendde/protenix_base_default_v1.0.0.pt")
    validate_weight_source("finetuned.pt")


def test_duplicate_sample_ids_and_unknown_nested_fields_are_rejected(tmp_path):
    path = tmp_path / "samples.jsonl"
    with pytest.raises(ManifestError, match="duplicate sample_id"):
        write_jsonl(path, [make_record(sample_id="same"), make_record(sample_id="same")])
    assert not path.exists()

    payload = dict(NESTED)
    payload["quality"] = dict(NESTED["quality"], quality_weigth=3.0)
    with pytest.raises(ManifestError, match="unknown quality fields"):
        SampleRecord.from_dict(payload)

    broken = dict(NESTED)
    broken["source"] = {"type": "experimental", "release_date": "2020-01-15"}
    with pytest.raises(ManifestError, match="missing source.database"):
        SampleRecord.from_dict(broken)
