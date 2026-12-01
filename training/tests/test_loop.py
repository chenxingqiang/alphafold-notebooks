"""Control loop, EMA, launch argv, and mixture sampling."""

from pathlib import Path

import pytest

from training.backends.base import StructureBatch, TrainStepResult
from training.backends.protenix.adapter import (
    ProtenixNotInstalled,
    import_protenix_training_api,
    pinned_checkout,
)
from training.configs.schema import load_phase1
from training.data.sampler import sample_mixture
from training.engine.checkpoint import CheckpointBundle, write_checkpoint
from training.engine.ema import Ema
from training.engine.launch import distributed_launch_argv
from training.engine.loop import initial_step, run_steps
from training.tests.support import make_config, make_record

ROOT = Path(__file__).resolve().parents[2]


class RecordingBackend:
    def __init__(self) -> None:
        self.steps: list[int] = []

    def training_step(self, batch, step: int) -> TrainStepResult:
        self.steps.append(step)
        return TrainStepResult(
            loss=float(step),
            loss_components={"diffusion": float(step)},
            label_dict=batch.label_dict,
            log_dict={},
        )


def _batches(n: int) -> list[StructureBatch]:
    return [
        StructureBatch(
            input_feature_dict={"i": index},
            label_full_dict={"i": index},
            label_dict={"i": index},
        )
        for index in range(n)
    ]


def test_run_steps_numbers_current_step_from_the_start():
    backend = RecordingBackend()
    logs = run_steps(backend, _batches(5), start_step=0, max_steps=3)
    assert backend.steps == [0, 1, 2]
    assert [item.loss for item in logs] == [0.0, 1.0, 2.0]


def test_resume_continues_after_the_saved_step_and_pretrained_init_restarts(tmp_path):
    config = make_config()
    provenance = {
        "git_commit": "abc123",
        "upstream_protenix_commit": "85767b811c40ed46e73a9b39519cf6bfca8701ba",
        "dataset_version": "D1",
        "model_name": config.model_name,
        "parameter_count": 368_480_000,
        "seed": 0,
        "step": 4,
    }
    resume = tmp_path / "resume"
    write_checkpoint(
        resume,
        CheckpointBundle(
            purpose="resume_training",
            provenance=provenance,
            training_state={"global_step": 4, "epoch": 0},
            data_manifest={"dataset_version": "D1", "sample_ids": ["a"]},
            config=config,
            weights={"w": [1.0]},
            ema_weights={"w": [1.0]},
            blobs={
                "optimizer": b"optimizer",
                "scheduler": b"scheduler",
                "rng": b"rng",
                "sampler": b"sampler",
            },
        ),
    )
    start = initial_step("resume_training", resume)
    backend = RecordingBackend()
    logs = run_steps(backend, _batches(2), start_step=start, max_steps=2)
    assert logs[0].step == 4
    assert backend.steps == [4, 5]
    assert initial_step("initialize_from_pretrained") == 0


def test_checkpoint_callback_fires_on_the_completed_step():
    seen: list[int] = []
    run_steps(
        RecordingBackend(),
        _batches(5),
        start_step=0,
        max_steps=4,
        checkpoint_interval=2,
        on_checkpoint=lambda completed, _result: seen.append(completed),
    )
    assert seen == [2, 4]


def test_ema_decay_matches_the_phase1_update_rule():
    ema = Ema(0.5)
    assert ema.update({"w": 0.0}) == {"w": 0.0}
    assert ema.update({"w": 1.0}) == {"w": 0.5}
    phase1 = load_phase1(ROOT / "training/configs/finetuning/phase1_ddp.yaml")
    assert phase1["finetune"].ema_decay == pytest.approx(0.999)


def test_phase1_launch_argv_requests_eight_processes_without_running_them():
    config = load_phase1(ROOT / "training/configs/finetuning/phase1_ddp.yaml")["finetune"]
    argv = distributed_launch_argv(config)
    assert argv[:5] == ["torchrun", "--nproc_per_node", "8", "--nnodes", "1"]
    assert "--crop-size" in argv
    assert argv[argv.index("--crop-size") + 1] == "384"
    assert argv[argv.index("--precision") + 1] == "bf16"
    assert argv[argv.index("--model-name") + 1] == "protenix_base_default_v1.0.0"
    assert argv[argv.index("--mode") + 1] == "finetune"


def test_mixture_respects_the_experimental_fraction_and_seed():
    records = [
        make_record(sample_id="exp", source_type="experimental"),
        make_record(
            sample_id="dist",
            source_type="distillation",
            teacher_model="openfold",
            teacher_version="1",
            teacher_confidence=0.9,
            license_id="recorded",
        ),
    ]
    experimental = sample_mixture(records, experimental_fraction=1.0, count=4, seed=1)
    distilled = sample_mixture(records, experimental_fraction=0.0, count=4, seed=1)
    assert {record.sample_id for record in experimental} == {"exp"}
    assert {record.sample_id for record in distilled} == {"dist"}
    assert sample_mixture(records, experimental_fraction=0.5, count=6, seed=7) == sample_mixture(
        records, experimental_fraction=0.5, count=6, seed=7
    )


def test_pinned_checkout_is_visible_and_does_not_construct_the_model():
    assert pinned_checkout().is_dir()
    try:
        api = import_protenix_training_api()
    except ProtenixNotInstalled as exc:
        assert "torch" in str(exc)
        assert "protenix-official" in str(exc)
    else:
        assert "Protenix" in api
        assert "ProtenixLoss" in api
