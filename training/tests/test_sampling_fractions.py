"""Quality-weighted draws, nested data fractions, and cutoff comparisons."""

import math

import pytest

from training.data.policy import PolicyError
from training.data.sampler import (
    nested_data_fraction,
    sample_quality_weighted,
    sampling_group,
)
from training.evaluation.comparison import cutoff_mismatch, same_training_cutoff
from training.tests.support import make_record


def _distill(sample_id: str, confidence: float) -> object:
    return make_record(
        sample_id=sample_id,
        source_type="distillation",
        database="AFDB",
        teacher_model="openfold",
        teacher_version="1",
        teacher_confidence=confidence,
        license_id="recorded",
        structure_group_id=sample_id,
        sequence_cluster_id=sample_id,
    )


def test_sampling_groups_follow_confidence():
    assert sampling_group(make_record()) == "experimental"
    assert sampling_group(_distill("high", 0.9)) == "distillation_high"
    assert sampling_group(_distill("mid", 0.6)) == "distillation_mid"
    assert sampling_group(_distill("low", 0.2)) == "distillation_low"
    assert sampling_group(_distill("none", 0.0)) == "distillation_low"
    missing = make_record(
        sample_id="missing",
        source_type="distillation",
        teacher_model="openfold",
        teacher_version="1",
        teacher_confidence=None,
        license_id="recorded",
    )
    assert sampling_group(missing) == "missing_confidence"


def test_quality_weighted_draw_skips_missing_confidence_and_prefers_high():
    records = [
        make_record(sample_id="exp"),
        _distill("high", 0.95),
        _distill("low", 0.1),
        make_record(
            sample_id="missing",
            source_type="distillation",
            teacher_model="openfold",
            teacher_version="1",
            teacher_confidence=None,
            license_id="recorded",
        ),
    ]
    drawn = sample_quality_weighted(records, count=200, seed=3)
    names = [record.sample_id for record in drawn]
    assert "missing" not in names
    assert names.count("high") > names.count("low")
    assert sample_quality_weighted(records, count=4, seed=3) == sample_quality_weighted(
        records, count=4, seed=3
    )


def test_quality_weighted_draw_skips_zero_loss_and_rejects_bad_inputs():
    drawn = sample_quality_weighted(
        [make_record(sample_id="exp"), _distill("zero", 0.0)],
        count=30,
        seed=1,
    )
    assert [record.sample_id for record in drawn] == ["exp"] * 30
    with pytest.raises(PolicyError, match="source_type"):
        sampling_group(make_record(source_type="predicted"))
    with pytest.raises(PolicyError, match="teacher_confidence"):
        sampling_group(_distill("nan", math.nan))
    with pytest.raises(PolicyError, match="multiplier"):
        sample_quality_weighted(
            [make_record()],
            count=1,
            seed=0,
            multipliers={"experimental": math.inf},
        )
    with pytest.raises(PolicyError, match="quality_weight"):
        sample_quality_weighted(
            [make_record(quality_weight=-1)],
            count=1,
            seed=0,
        )


def test_nested_fractions_share_one_shuffle():
    records = [make_record(sample_id=f"s{i}", structure_group_id=f"g{i}") for i in range(20)]
    small = nested_data_fraction(records, 0.25, seed=9)
    medium = nested_data_fraction(records, 0.5, seed=9)
    full = nested_data_fraction(records, 1.0, seed=9)
    small_ids = [record.sample_id for record in small]
    medium_ids = [record.sample_id for record in medium]
    full_ids = [record.sample_id for record in full]
    assert len(small_ids) == 5
    assert len(medium_ids) == 10
    assert len(full_ids) == 20
    assert medium_ids[: len(small_ids)] == small_ids
    assert full_ids[: len(medium_ids)] == medium_ids


def test_nested_fraction_keeps_structure_groups_intact():
    records = [
        make_record(sample_id="a1", structure_group_id="A"),
        make_record(sample_id="b1", structure_group_id="B"),
        make_record(sample_id="a2", structure_group_id="A"),
        make_record(sample_id="c1", structure_group_id="C"),
        make_record(sample_id="b2", structure_group_id="B"),
    ]
    chosen = nested_data_fraction(records, 1 / 3, seed=4)
    groups = {record.structure_group_id for record in chosen}
    assert len(groups) == 1
    group_id = groups.pop()
    assert [record.sample_id for record in chosen] == [
        record.sample_id for record in records if record.structure_group_id == group_id
    ]
    with pytest.raises(PolicyError, match="fraction"):
        nested_data_fraction(records, math.nan, seed=4)


def test_opendde_v2_is_not_the_same_cutoff_as_the_protenix_baseline():
    assert same_training_cutoff("protenix_base_default_v1.0.0", "opendde_v1")
    assert cutoff_mismatch("protenix_base_default_v1.0.0", "opendde_v1") is None
    mismatch = cutoff_mismatch("protenix_base_default_v1.0.0", "opendde_v2")
    assert mismatch is not None
    assert "2021-09-30" in mismatch
    assert "2025-06-30" in mismatch
