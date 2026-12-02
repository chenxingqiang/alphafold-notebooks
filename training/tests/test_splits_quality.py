"""Temporal splits, complex grouping, and distillation weights."""

import pytest

from training.data.manifest import ManifestError
from training.data.policy import PolicyError
from training.data.quality import sample_loss_weight, summarize_weights
from training.data.splits import (
    LeakageError,
    SplitAssignment,
    SplitPolicy,
    assert_no_homology_leakage,
    assign_splits,
)
from training.tests.support import make_record

POLICY = SplitPolicy(train_cutoff="2021-09-30", valid_cutoff="2022-09-30")


def _assigned(records):
    assignments = assign_splits(records, POLICY)
    return {item.sample_id: item for item in assignments}


def test_cutoff_boundaries_follow_the_earliest_cluster_date():
    records = [
        make_record(sample_id="on_train", release_date="2021-09-30"),
        make_record(
            sample_id="valid_start",
            release_date="2021-10-01",
            sequence_cluster_id="cluster_valid",
            structure_group_id="valid_start",
        ),
        make_record(
            sample_id="on_valid",
            release_date="2022-09-30",
            sequence_cluster_id="cluster_valid_end",
            structure_group_id="on_valid",
        ),
        make_record(
            sample_id="test_start",
            release_date="2022-10-01",
            sequence_cluster_id="cluster_test",
            structure_group_id="test_start",
        ),
    ]
    assigned = _assigned(records)
    assert assigned["on_train"].split == "train"
    assert assigned["on_train"].reason == "cluster_train"
    assert assigned["valid_start"].split == "valid"
    assert assigned["on_valid"].split == "valid"
    assert assigned["test_start"].split == "test"
    assert assigned["test_start"].reason == "cluster_test"


def test_later_homolog_stays_in_train_with_its_cluster():
    records = [
        make_record(sample_id="early", release_date="2020-01-01", structure_group_id="early"),
        make_record(sample_id="late", release_date="2024-01-01", structure_group_id="late"),
    ]
    assigned = _assigned(records)
    assert assigned["early"].split == "train"
    assert assigned["late"].split == "train"
    assert_no_homology_leakage(records, list(assigned.values()))


def test_hand_built_homology_leak_is_rejected():
    records = [
        make_record(sample_id="a"),
        make_record(sample_id="b", release_date="2024-01-01"),
    ]
    leaked = [
        SplitAssignment("a", "train", "cluster_train"),
        SplitAssignment("b", "test", "cluster_test"),
    ]
    with pytest.raises(LeakageError, match="cluster_001"):
        assert_no_homology_leakage(records, leaked)


def test_complex_that_would_span_splits_is_excluded():
    records = [
        make_record(
            sample_id="chain_a",
            release_date="2020-01-01",
            sequence_cluster_id="old_cluster",
            structure_group_id="complex_1",
        ),
        make_record(
            sample_id="chain_b",
            release_date="2023-01-01",
            sequence_cluster_id="new_cluster",
            structure_group_id="complex_1",
        ),
    ]
    assigned = _assigned(records)
    assert assigned["chain_a"].split == "excluded_conflict"
    assert assigned["chain_b"].split == "excluded_conflict"
    assert "span" in assigned["chain_a"].reason
    assert "train" in assigned["chain_a"].reason
    assert "test" in assigned["chain_a"].reason
    assert_no_homology_leakage(records, list(assigned.values()))


def test_complex_whose_chains_share_a_split_stays_together():
    records = [
        make_record(sample_id="chain_a", structure_group_id="complex_2"),
        make_record(sample_id="chain_b", structure_group_id="complex_2"),
    ]
    assigned = _assigned(records)
    assert assigned["chain_a"].split == "train"
    assert assigned["chain_b"].split == "train"


def test_distillation_weight_tracks_teacher_confidence():
    experimental = make_record(quality_weight=2.0)
    low = make_record(
        sample_id="low",
        source_type="distillation",
        teacher_confidence=0.2,
        quality_weight=1.0,
    )
    high = make_record(
        sample_id="high",
        source_type="distillation",
        teacher_confidence=0.9,
        quality_weight=1.0,
    )
    missing = make_record(
        sample_id="missing",
        source_type="distillation",
        teacher_confidence=None,
    )
    assert sample_loss_weight(experimental, lambda_d=0.5).weight == 2.0
    assert sample_loss_weight(experimental, lambda_d=0.5).kind == "experimental"
    low_weight = sample_loss_weight(low, lambda_d=0.5)
    high_weight = sample_loss_weight(high, lambda_d=0.5)
    missing_weight = sample_loss_weight(missing, lambda_d=0.5)
    assert low_weight.weight == pytest.approx(0.1)
    assert high_weight.weight == pytest.approx(0.45)
    assert low_weight.weight < high_weight.weight
    assert missing_weight.weight == 0.0
    assert missing_weight.kind == "missing_confidence"
    summary = summarize_weights([experimental, low, high, missing], lambda_d=0.5)
    assert summary["missing_confidence_count"] == 1
    with pytest.raises(PolicyError, match="quality_weight"):
        sample_loss_weight(make_record(quality_weight=-1.0), lambda_d=0.5)
    with pytest.raises(PolicyError, match="lambda_d"):
        sample_loss_weight(low, lambda_d=-0.1)
    with pytest.raises(ManifestError, match="duplicate sample_id"):
        assign_splits(
            [make_record(sample_id="dup"), make_record(sample_id="dup")],
            POLICY,
        )
