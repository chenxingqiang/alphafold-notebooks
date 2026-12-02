"""Preprocessing readiness does not download the training bundle."""

import gzip
from pathlib import Path

import pytest

from training.backends.protenix.adapter import pinned_checkout
from training.data.manifest import ManifestError
from training.data.readiness import (
    BASELINE_DATA_VERSION,
    BASELINE_INDEX,
    inspect_preprocessing,
    read_index_table,
)

ROOT = Path(__file__).resolve().parents[2]


def test_empty_data_root_names_the_baseline_download(tmp_path, monkeypatch):
    monkeypatch.setattr("training.data.readiness._missing_modules", lambda: ("torch",))
    report = inspect_preprocessing(pinned_checkout(), tmp_path)
    assert report.can_preprocess_new_cif is False
    assert report.has_baseline_training_cache is False
    assert "common/components.cif" in report.missing_files
    assert BASELINE_INDEX in report.missing_files
    assert report.missing_python_modules == ("torch",)
    assert report.missing_checkout == ()
    assert report.download_argv[-2:] == ("--version", BASELINE_DATA_VERSION)
    assert report.download_argv[1].endswith("scripts/database/download_protenix_data.sh")
    assert (pinned_checkout() / "scripts/database/download_protenix_data.sh").is_file()


def test_present_ccd_and_cache_flip_the_two_readiness_flags(tmp_path, monkeypatch):
    for relative in (
        "common/components.cif",
        "common/components.cif.rdkit_mol.pkl",
        "common/clusters-by-entity-40.txt",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    bio = tmp_path / "mmcif_bioassembly"
    bio.mkdir()
    (bio / "7xyz.pkl.gz").write_bytes(b"pkl")
    index = tmp_path / BASELINE_INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text("x", encoding="utf-8")
    monkeypatch.setattr("training.data.readiness._missing_modules", lambda: ())
    report = inspect_preprocessing(pinned_checkout(), tmp_path)
    assert report.missing_python_modules == ()
    assert report.missing_files == ()
    assert report.can_preprocess_new_cif is True
    assert report.has_baseline_training_cache is True


def test_gzipped_index_rows_become_manifest_records(tmp_path):
    text = (
        "type,pdb_id,cluster_id,assembly_id,release_date,resolution,"
        "entity_1_id,chain_1_id,mol_1_type,cluster_1_id,"
        "entity_2_id,chain_2_id,mol_2_type,cluster_2_id\n"
        'chain,7xyz,cluster_001,1,2020-01-15,2.1,1,A,protein,struct_001,"","","",""\n'
    )
    path = tmp_path / "indices.csv.gz"
    with gzip.open(path, "wt", newline="") as handle:
        handle.write(text)
    loaded = read_index_table(
        path,
        dataset_version="D0",
        license_id="PDB-CC0",
        structure_dir=tmp_path / "mmcif",
        limit=1,
    )
    assert loaded.records[0].sample_id == "7xyz_1_chain_A"
    assert loaded.records[0].structure_path.endswith("7xyz.cif")
    assert loaded.records[0].release_date == "2020-01-15"
    assert loaded.skipped == ()


def test_index_reader_keeps_assemblies_distinct_and_skips_bad_rows(tmp_path):
    header = (
        "type,pdb_id,cluster_id,assembly_id,release_date,resolution,"
        "entity_1_id,chain_1_id,mol_1_type,cluster_1_id,"
        "entity_2_id,chain_2_id,mol_2_type,cluster_2_id\n"
    )
    rows = (
        'chain,7xyz,cluster_001,1,2020-01-15,2.1,1,A,protein,struct_001,"","","",""\n'
        'chain,7xyz,cluster_001,2,2020-01-15,2.1,1,A,protein,struct_001,"","","",""\n'
        'chain,7xyz,cluster_001,3,,2.1,1,A,protein,struct_001,"","","",""\n'
    )
    path = tmp_path / "indices.csv"
    path.write_text(header + rows, encoding="utf-8")
    loaded = read_index_table(
        path,
        dataset_version="D0",
        license_id="PDB-CC0",
        structure_dir=tmp_path / "mmcif",
    )
    assert [record.sample_id for record in loaded.records] == [
        "7xyz_1_chain_A",
        "7xyz_2_chain_A",
    ]
    assert len(loaded.skipped) == 1
    assert read_index_table(
        path,
        dataset_version="D0",
        license_id="PDB-CC0",
        structure_dir=tmp_path / "mmcif",
        limit=0,
    ).records == ()


def test_distillation_rows_carry_teacher_metadata(tmp_path):
    text = (
        "type,pdb_id,cluster_id,assembly_id,release_date,resolution,"
        "entity_1_id,chain_1_id,mol_1_type,cluster_1_id,"
        "entity_2_id,chain_2_id,mol_2_type,cluster_2_id\n"
        'chain,7xyz,cluster_001,1,2020-01-15,2.1,1,A,protein,struct_001,"","","",""\n'
    )
    path = tmp_path / "indices.csv"
    path.write_text(text, encoding="utf-8")
    loaded = read_index_table(
        path,
        dataset_version="D0",
        license_id="recorded",
        structure_dir=tmp_path / "mmcif",
        source_type="distillation",
        teacher_model="openfold",
        teacher_version="1",
        teacher_confidence=0.8,
    )
    assert loaded.records[0].teacher_model == "openfold"
    assert loaded.skipped == ()


def test_missing_pdb_column_is_a_manifest_error(tmp_path):
    path = tmp_path / "indices.csv"
    path.write_text("type,cluster_id\nchain,c1\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="pdb_id"):
        read_index_table(
            path,
            dataset_version="D0",
            license_id="PDB-CC0",
            structure_dir=tmp_path,
        )


def test_empty_cache_and_missing_script_are_not_ready(tmp_path, monkeypatch):
    monkeypatch.setattr("training.data.readiness._missing_modules", lambda: ())
    for relative in (
        "common/components.cif",
        "common/components.cif.rdkit_mol.pkl",
        "common/clusters-by-entity-40.txt",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    (tmp_path / "mmcif_bioassembly").mkdir()
    index = tmp_path / BASELINE_INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_bytes(b"")
    report = inspect_preprocessing(tmp_path / "not-a-checkout", tmp_path)
    assert "common/components.cif" in report.missing_files
    assert "mmcif_bioassembly" in report.missing_files
    assert BASELINE_INDEX in report.missing_files
    assert report.missing_checkout == ("scripts/prepare_training_data.py",)
    assert report.can_preprocess_new_cif is False
    assert report.has_baseline_training_cache is False
