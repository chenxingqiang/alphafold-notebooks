"""Quality-weighted draws, nested data fractions, and cutoff comparisons."""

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


def test_nested_fractions_share_one_shuffle():
    records = [make_record(sample_id=f"s{i}", structure_group_id=f"g{i}") for i in range(20)]
    small = nested_data_fraction(records, 0.25, seed=9)
    medium = nested_data_fraction(records, 0.5, seed=9)
    full = nested_data_fraction(records, 1.0, seed=9)
    small_ids = [record.sample_id for record in small]
    medium_ids = [record.sample_id for record in medium]
    full_ids = [record.sample_id for record in full]
    assert medium_ids[: len(small_ids)] == small_ids
    assert full_ids[: len(medium_ids)] == medium_ids
    assert len(full_ids) == 20


def test_opendde_v2_is_not_the_same_cutoff_as_the_protenix_baseline():
    assert same_training_cutoff("protenix_base_default_v1.0.0", "opendde_v1")
    assert cutoff_mismatch("protenix_base_default_v1.0.0", "opendde_v1") is None
    mismatch = cutoff_mismatch("protenix_base_default_v1.0.0", "opendde_v2")
    assert mismatch is not None
    assert "2021-09-30" in mismatch
    assert "2025-06-30" in mismatch
