"""Preprocessing argv, index rows, and the Protenix feature-key contract."""

from pathlib import Path

import pytest

from training.backends.protenix.adapter import pinned_checkout
from training.data.features import FEATURE_KEYS, LABEL_KEYS, FeatureContractError, validate_structure_batch
from training.data.manifest import ManifestError
from training.data.preprocess import index_row_to_record, prepare_argv
from training.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]


def _chain_row(**overrides) -> dict[str, str]:
    row = {
        "type": "chain",
        "pdb_id": "7xyz",
        "cluster_id": "cluster_001",
        "assembly_id": "1",
        "release_date": "2020-01-15",
        "resolution": "2.1",
        "entity_1_id": "1",
        "chain_1_id": "A",
        "mol_1_type": "protein",
        "cluster_1_id": "struct_001",
        "entity_2_id": "",
        "chain_2_id": "",
        "mol_2_type": "",
        "cluster_2_id": "",
    }
    row.update(overrides)
    return row


def test_prepare_argv_points_at_the_pinned_script_and_stays_outside_git(tmp_path):
    argv = prepare_argv(
        checkout=pinned_checkout(),
        input_path=tmp_path / "cif",
        output_csv=tmp_path / "indices.csv",
        bio_output_dir=tmp_path / "bio",
        repo_root=ROOT,
        cluster_file=tmp_path / "clusters.txt",
        n_cpu=4,
    )
    assert argv[1].endswith("scripts/prepare_training_data.py")
    assert pinned_checkout().as_posix() in argv[1]
    assert argv[argv.index("-n") + 1] == "4"
    assert "-c" in argv
    assert "-d" not in argv
    distilled = prepare_argv(
        checkout=pinned_checkout(),
        input_path=tmp_path / "cif",
        output_csv=tmp_path / "indices.csv",
        bio_output_dir=tmp_path / "bio",
        repo_root=ROOT,
        distillation=True,
    )
    assert distilled[-1] == "-d"
    with pytest.raises(ConfigError, match="git repository"):
        prepare_argv(
            checkout=pinned_checkout(),
            input_path=tmp_path / "cif",
            output_csv=ROOT / "training" / "indices.csv",
            bio_output_dir=tmp_path / "bio",
            repo_root=ROOT,
        )


def test_index_row_becomes_a_manifest_record():
    record = index_row_to_record(
        _chain_row(),
        dataset_version="D0",
        license_id="PDB-CC0",
        structure_path="structures/7xyz.cif",
    )
    assert record.sample_id == "7xyz_1_chain_A"
    assert record.sequence_cluster_id == "cluster_001"
    assert record.structure_group_id == "7xyz_1"
    assert record.release_date == "2020-01-15"
    assert record.resolution == pytest.approx(2.1)
    unknown = index_row_to_record(
        _chain_row(resolution="-1"),
        dataset_version="D0",
        license_id="PDB-CC0",
        structure_path="structures/7xyz.cif",
    )
    assert unknown.resolution is None


def test_index_row_requires_release_date_and_interface_partner():
    row = _chain_row()
    del row["release_date"]
    with pytest.raises(ManifestError, match="release_date"):
        index_row_to_record(
            row,
            dataset_version="D0",
            license_id="PDB-CC0",
            structure_path="structures/7xyz.cif",
        )
    with pytest.raises(ManifestError, match="chain_2_id"):
        index_row_to_record(
            _chain_row(type="interface", chain_2_id=""),
            dataset_version="D0",
            license_id="PDB-CC0",
            structure_path="structures/7xyz.cif",
        )


def test_structure_batch_requires_the_pinned_feature_keys():
    features = {key: 0 for key in FEATURE_KEYS}
    labels = {key: 0 for key in LABEL_KEYS}
    validate_structure_batch(
        {
            "input_feature_dict": features,
            "label_full_dict": labels,
            "label_dict": dict(labels),
        }
    )
    broken = dict(features)
    del broken["residue_index"]
    with pytest.raises(FeatureContractError, match="residue_index"):
        validate_structure_batch(
            {
                "input_feature_dict": broken,
                "label_full_dict": labels,
                "label_dict": labels,
            }
        )
