"""Declared scaling ladder and the anchored width estimate."""

from pathlib import Path

from training.scaling.ladder import estimate_parameter_count, load_ladder

ROOT = Path(__file__).resolve().parents[2]
LADDER = ROOT / "training/configs/scaling/ladder.yaml"


def test_s0_is_the_published_v1_count_and_wider_rungs_estimate_higher():
    rungs = load_ladder(LADDER)
    assert [rung.rung_id for rung in rungs] == ["S0", "S1", "S2", "S3", "S4"]
    s0 = rungs[0]
    assert s0.model_name == "protenix_base_default_v1.0.0"
    assert s0.official_parameters == 368_480_000
    assert s0.c_z == 128
    assert s0.c_m == 64
    assert s0.distributed == "ddp"
    assert s0.weight_policy == "allowed"
    assert (
        estimate_parameter_count(s0.c_z, s0.c_m, s0.pairformer_blocks, s0.c_s)
        == 368_480_000
    )
    estimates = [
        estimate_parameter_count(rung.c_z, rung.c_m, rung.pairformer_blocks, rung.c_s)
        for rung in rungs
    ]
    assert estimates == sorted(estimates)
    assert len(set(estimates)) == len(estimates)
    targets = [rung.target_parameters for rung in rungs]
    assert targets == sorted(targets)
    assert len(set(targets)) == len(targets)
    assert rungs[-1].distributed == "fsdp_pair_sharding"
    assert all(rung.weight_policy == "allowed" for rung in rungs)
