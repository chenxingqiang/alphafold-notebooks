"""Training modes, AdamW groups, checkpoints, and the step-call contract."""

from pathlib import Path

import pytest

from training.backends.base import StructureBatch, build_train_step_kwargs
from training.configs.schema import (
    ConfigError,
    load_model_card,
    load_phase1,
    load_training_config,
    validate_training_config,
)
from training.data.policy import PolicyError
from training.engine.checkpoint import (
    CheckpointBundle,
    checkpoint_files,
    read_provenance,
    read_training_state,
    write_checkpoint,
)
from training.engine.optimizer import (
    TrainablePolicy,
    apply_trainable_policy,
    build_adamw_param_groups,
    validate_trainable_policy,
)
from training.tests.support import make_config

ROOT = Path(__file__).resolve().parents[2]


class FlagParameter:
    def __init__(self, dim: int):
        self._dim = dim
        self.requires_grad = True

    def dim(self) -> int:
        return self._dim


class TinyModule:
    def __init__(self):
        self._params = {
            "pairformer.weight": FlagParameter(2),
            "pairformer.bias": FlagParameter(1),
            "diffusion.weight": FlagParameter(2),
            "confidence_head.weight": FlagParameter(2),
            "confidence_head.bias": FlagParameter(1),
        }

    def named_parameters(self):
        return list(self._params.items())


def test_phase1_profiles_share_the_cluster_budget():
    profiles = load_phase1(ROOT / "training/configs/finetuning/phase1_ddp.yaml")
    assert set(profiles) == {"finetune", "continue_pretrain"}
    for name, config in profiles.items():
        assert config.mode == name
        assert config.gpu_model == "8xA800-80GB"
        assert config.num_gpus == 8
        assert config.distributed_strategy == "ddp"
        assert config.precision == "bf16"
        assert config.crop_size == 384
        assert config.optimizer_name == "adamw"
        assert config.ema_decay == 0.999
        assert config.model_name == "protenix_base_default_v1.0.0"
        assert config.initialize_from_pretrained == "pretrained.pt"
        assert config.resume_training is None
    assert profiles["finetune"].output_dir != profiles["continue_pretrain"].output_dir


def test_random_init_pretrain_has_neither_resume_nor_pretrained_init():
    config = load_training_config(ROOT / "training/configs/pretraining/random_init.yaml")
    assert config.mode == "pretrain"
    assert config.resume_training is None
    assert config.initialize_from_pretrained is None


def test_model_card_records_the_public_v1_baseline():
    card = load_model_card(ROOT / "training/configs/models/protenix_base_default_v1.0.0.yaml")
    assert card.name == "protenix_base_default_v1.0.0"
    assert card.parameter_count == 368_480_000
    assert card.parameter_count_millions == pytest.approx(368.48)
    assert card.wwpdb_cutoff == "2021-09-30"
    assert card.license == "Apache-2.0"
    assert card.weights_redistributable is True
    assert card.c_z == 128
    assert card.c_m == 64
    assert card.pairformer_blocks == 48
    assert card.template_blocks == 2
    assert card.same_size_data_refresh_cutoff == "2025-06-30"
    assert "protenix-v2" in card.refused_init_models
    assert "alphafold3" in card.refused_init_models


def test_resume_and_pretrained_init_cannot_replace_each_other():
    with pytest.raises(ConfigError, match="resume_training"):
        make_config(resume_training="resume/", initialize_from_pretrained="pretrained.pt")
    with pytest.raises(ConfigError, match="initialize_from_pretrained"):
        make_config(
            mode="pretrain",
            initialize_from_pretrained="pretrained.pt",
            resume_training=None,
        )
    bare = make_config(
        validate=False,
        resume_training=None,
        initialize_from_pretrained=None,
    )
    with pytest.raises(ConfigError, match="finetune"):
        validate_training_config(bare)


def test_lora_and_confidence_weights_are_gated():
    with pytest.raises(ConfigError, match="finetuning/modules/lora.py"):
        make_config(strategy="lora")
    with pytest.raises(ConfigError, match="confidence_only"):
        make_config(strategy="confidence_only", alpha_diffusion=1.0, alpha_distogram=0.0)
    config = make_config(strategy="confidence_only", alpha_diffusion=0.0, alpha_distogram=0.0)
    assert config.strategy == "confidence_only"


def test_v2_initialization_path_is_rejected():
    with pytest.raises(PolicyError, match="forbidden"):
        make_config(initialize_from_pretrained="runs/protenix-v2.pt")
    with pytest.raises(ConfigError, match="protenix_base_default_v1.0.0"):
        make_config(model_name="protenix_base_20250630_v1.0.0")


def test_empty_selective_pattern_is_rejected():
    with pytest.raises(ConfigError, match="non-empty"):
        validate_trainable_policy(
            TrainablePolicy(
                strategy="selective",
                learning_rate=1e-4,
                weight_decay=0.01,
                groups=((" ", 1e-4),),
            )
        )


def test_adamw_groups_respect_requires_grad_and_substring_lr():
    module = TinyModule()
    policy = TrainablePolicy(
        strategy="selective",
        learning_rate=1e-4,
        weight_decay=0.01,
        groups=(("pairformer", 1e-4), ("diffusion", 1e-5)),
    )
    apply_trainable_policy(module, policy)
    groups = build_adamw_param_groups(module, policy)
    names = [name for group in groups for name in group["names"]]
    assert "confidence_head.weight" not in names
    assert "confidence_head.bias" not in names
    assert all(param.requires_grad for group in groups for param in group["params"])
    by_name = {name: group for group in groups for name in group["names"]}
    assert by_name["pairformer.weight"]["lr"] == pytest.approx(1e-4)
    assert by_name["diffusion.weight"]["lr"] == pytest.approx(1e-5)
    assert by_name["pairformer.weight"]["weight_decay"] == pytest.approx(0.01)
    assert by_name["pairformer.bias"]["weight_decay"] == 0.0

    frozen = TinyModule()
    frozen._params["confidence_head.weight"].requires_grad = False
    full_groups = build_adamw_param_groups(
        frozen,
        TrainablePolicy(strategy="full", learning_rate=1e-4, weight_decay=0.01),
    )
    full_names = [name for group in full_groups for name in group["names"]]
    assert "confidence_head.weight" not in full_names
    assert "pairformer.weight" in full_names


def test_confidence_only_freezes_the_trunk():
    module = TinyModule()
    policy = TrainablePolicy(
        strategy="confidence_only",
        learning_rate=1e-5,
        weight_decay=0.0,
        alpha_diffusion=0.0,
        alpha_distogram=0.0,
    )
    apply_trainable_policy(module, policy)
    names = [name for group in build_adamw_param_groups(module, policy) for name in group["names"]]
    assert names == ["confidence_head.weight", "confidence_head.bias"] or set(names) == {
        "confidence_head.weight",
        "confidence_head.bias",
    }


def test_checkpoint_file_sets_keep_resume_and_init_apart(tmp_path):
    assert "optimizer.pt" in checkpoint_files("resume_training")
    assert "rng_state.pt" in checkpoint_files("resume_training")
    assert "optimizer.pt" not in checkpoint_files("initialize_from_pretrained")
    assert "rng_state.pt" not in checkpoint_files("initialize_from_pretrained")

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
    resume_dir = tmp_path / "resume"
    write_checkpoint(
        resume_dir,
        CheckpointBundle(
            purpose="resume_training",
            provenance=provenance,
            training_state={"global_step": 4, "epoch": 1},
            data_manifest={"dataset_version": "D1", "sample_ids": ["a", "b"]},
            config=config,
            weights={"w": [1.0, 2.0]},
            ema_weights={"w": [1.0, 2.0]},
            blobs={
                "optimizer": b"optimizer",
                "scheduler": b"scheduler",
                "rng": b"rng",
                "sampler": b"sampler",
            },
        ),
    )
    assert set(checkpoint_files("resume_training")) <= {path.name for path in resume_dir.iterdir()}
    assert read_provenance(resume_dir)["step"] == 4
    assert read_training_state(resume_dir)["global_step"] == 4

    init_dir = tmp_path / "init"
    write_checkpoint(
        init_dir,
        CheckpointBundle(
            purpose="initialize_from_pretrained",
            provenance=provenance,
            training_state=None,
            data_manifest=None,
            config=None,
            weights={"w": [1.0]},
            ema_weights={"w": [1.0]},
            blobs={},
        ),
    )
    written = {path.name for path in init_dir.iterdir()}
    assert written == set(checkpoint_files("initialize_from_pretrained"))
    assert "optimizer.pt" not in written
    with pytest.raises(ConfigError):
        write_checkpoint(
            tmp_path / "mixed",
            CheckpointBundle(
                purpose="initialize_from_pretrained",
                provenance=provenance,
                training_state=None,
                data_manifest=None,
                config=None,
                weights={"w": [1.0]},
                ema_weights={"w": [1.0]},
                blobs={"optimizer": b"optimizer"},
            ),
        )


def _resume_bundle(config, provenance, step: int) -> CheckpointBundle:
    state = dict(provenance)
    return CheckpointBundle(
        purpose="resume_training",
        provenance=state,
        training_state={"global_step": step, "epoch": 1},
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
    )


def test_checkpoint_keeps_a_complete_directory(tmp_path):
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
    incomplete = dict(provenance)
    del incomplete["git_commit"]
    missing = tmp_path / "missing"
    with pytest.raises(ConfigError, match="provenance"):
        write_checkpoint(missing, _resume_bundle(config, incomplete, 1))
    assert not missing.exists()

    resume = tmp_path / "resume"
    write_checkpoint(resume, _resume_bundle(config, provenance, 4))
    with pytest.raises(ConfigError, match="step 4"):
        write_checkpoint(resume, _resume_bundle(config, provenance, 3))
    assert read_training_state(resume)["global_step"] == 4

    target = tmp_path / "target"
    target.mkdir()
    (target / "keep").write_text("safe", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ConfigError, match="symlink"):
        write_checkpoint(link, _resume_bundle(config, provenance, 1))
    assert (target / "keep").read_text(encoding="utf-8") == "safe"


def test_quoted_false_is_not_a_boolean(tmp_path):
    source = (ROOT / "training/configs/models/protenix_base_default_v1.0.0.yaml").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "card.yaml"
    path.write_text(
        source.replace("weights_redistributable: true", 'weights_redistributable: "false"'),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="weights_redistributable"):
        load_model_card(path)


class RecordingBackend:
    def training_step(self, batch, step):
        self.kwargs = build_train_step_kwargs(batch, step)
        return self.kwargs


def test_step_kwargs_use_the_protenix_train_signature():
    config = make_config()
    batch = StructureBatch(
        input_feature_dict={"feat": 1},
        label_full_dict={"full": 2},
        label_dict={"label": 3},
        symmetric_permutation="perm",
    )
    kwargs = RecordingBackend().training_step(batch, 7)
    assert config.mode == "finetune"
    assert kwargs["mode"] == "train"
    assert kwargs["current_step"] == 7
    assert kwargs["input_feature_dict"] == {"feat": 1}
    assert kwargs["label_full_dict"] == {"full": 2}
    assert kwargs["label_dict"] == {"label": 3}
    assert kwargs["symmetric_permutation"] == "perm"
    assert kwargs["mc_dropout_apply_rate"] == 0
