"""Preprocessing readiness does not download the training bundle."""

import gzip
from pathlib import Path

from training.backends.protenix.adapter import pinned_checkout
from training.data.readiness import (
    BASELINE_DATA_VERSION,
    BASELINE_INDEX,
    inspect_preprocessing,
    read_index_table,
)

ROOT = Path(__file__).resolve().parents[2]


def test_empty_data_root_names_the_baseline_download(tmp_path):
    report = inspect_preprocessing(pinned_checkout(), tmp_path)
    assert report.can_preprocess_new_cif is False
    assert report.has_baseline_training_cache is False
    assert "common/components.cif" in report.missing_files
    assert BASELINE_INDEX in report.missing_files
    assert "torch" in report.missing_python_modules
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
    index = tmp_path / BASELINE_INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text("x", encoding="utf-8")
    monkeypatch.setattr(
        "training.data.readiness.importlib.util.find_spec",
        lambda name: object(),
    )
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
    records = read_index_table(
        path,
        dataset_version="D0",
        license_id="PDB-CC0",
        structure_dir=tmp_path / "mmcif",
        limit=1,
    )
    assert records[0].sample_id == "7xyz_chain_A"
    assert records[0].structure_path.endswith("7xyz.cif")
    assert records[0].release_date == "2020-01-15"
