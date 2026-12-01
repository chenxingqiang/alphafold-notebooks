"""Validated training configs and the public Protenix-v1 model card."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from training.configs.yaml_util import load_yaml
from training.data.policy import APPROVED_BASELINE, is_approved_baseline, validate_weight_source
from training.engine.optimizer import TrainablePolicy, validate_trainable_policy
from training.errors import ConfigError

MODES = frozenset({"pretrain", "continue_pretrain", "finetune"})


@dataclass(frozen=True)
class TrainingConfig:
    mode: str
    backend: str
    model_name: str
    train_manifest: str
    valid_manifest: str
    optimizer_name: str
    learning_rate: float
    weight_decay: float
    distributed_strategy: str
    precision: str
    crop_size: int
    ema_decay: float
    strategy: str
    trainable_groups: tuple[tuple[str, float], ...]
    alpha_diffusion: float
    alpha_distogram: float
    resume_training: str | None
    initialize_from_pretrained: str | None
    seed: int
    dataset_version: str
    output_dir: str
    save_interval: int
    num_gpus: int
    gpu_model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "backend": self.backend,
            "model_name": self.model_name,
            "train_manifest": self.train_manifest,
            "valid_manifest": self.valid_manifest,
            "optimizer_name": self.optimizer_name,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "distributed_strategy": self.distributed_strategy,
            "precision": self.precision,
            "crop_size": self.crop_size,
            "ema_decay": self.ema_decay,
            "strategy": self.strategy,
            "trainable_groups": [
                {"pattern": pattern, "learning_rate": learning_rate}
                for pattern, learning_rate in self.trainable_groups
            ],
            "alpha_diffusion": self.alpha_diffusion,
            "alpha_distogram": self.alpha_distogram,
            "resume_training": self.resume_training,
            "initialize_from_pretrained": self.initialize_from_pretrained,
            "seed": self.seed,
            "dataset_version": self.dataset_version,
            "output_dir": self.output_dir,
            "save_interval": self.save_interval,
            "num_gpus": self.num_gpus,
            "gpu_model": self.gpu_model,
        }

    def trainable_policy(self) -> TrainablePolicy:
        return TrainablePolicy(
            strategy=self.strategy,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            groups=self.trainable_groups,
            alpha_diffusion=self.alpha_diffusion,
            alpha_distogram=self.alpha_distogram,
        )


@dataclass(frozen=True)
class ModelCard:
    name: str
    parameter_count: int
    parameter_count_millions: float
    wwpdb_cutoff: str
    license: str
    weights_redistributable: bool
    upstream_commit: str
    c_s: int
    c_z: int
    c_m: int
    pairformer_blocks: int
    template_blocks: int
    n_cycle: int
    role: str
    same_size_data_refresh: str
    same_size_data_refresh_cutoff: str
    refused_init_models: tuple[str, ...]


def load_training_config(path: str | Path) -> TrainingConfig:
    document = load_yaml(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "profiles" in document:
        raise ConfigError(f"{path} is not a single training config")
    return validate_training_config(config_from_mapping(document))


def load_phase1(path: str | Path) -> dict[str, TrainingConfig]:
    """Load the shared 8×A800 profile set."""
    document = load_yaml(Path(path).read_text(encoding="utf-8"))
    shared = document["shared"]
    loaded: dict[str, TrainingConfig] = {}
    for name, profile in document["profiles"].items():
        merged = dict(shared)
        merged.update(profile)
        loaded[name] = validate_training_config(config_from_mapping(merged))
    return loaded


def load_model_card(path: str | Path) -> ModelCard:
    document = load_yaml(Path(path).read_text(encoding="utf-8"))
    redistributable = document["weights_redistributable"]
    if not isinstance(redistributable, bool):
        raise ConfigError("weights_redistributable must be a boolean")
    return ModelCard(
        name=document["name"],
        parameter_count=int(document["parameter_count"]),
        parameter_count_millions=float(document["parameter_count_millions"]),
        wwpdb_cutoff=document["wwpdb_cutoff"],
        license=document["license"],
        weights_redistributable=redistributable,
        upstream_commit=document["upstream_commit"],
        c_s=int(document["c_s"]),
        c_z=int(document["c_z"]),
        c_m=int(document["c_m"]),
        pairformer_blocks=int(document["pairformer_blocks"]),
        template_blocks=int(document["template_blocks"]),
        n_cycle=int(document["n_cycle"]),
        role=document["role"],
        same_size_data_refresh=document["same_size_data_refresh"],
        same_size_data_refresh_cutoff=document["same_size_data_refresh_cutoff"],
        refused_init_models=tuple(document["refused_init_models"]),
    )


def config_from_mapping(mapping: Mapping[str, Any]) -> TrainingConfig:
    raw_groups = mapping["trainable_groups"] or []
    groups = tuple(
        (str(item["pattern"]), float(item["learning_rate"])) for item in raw_groups
    )
    return TrainingConfig(
        mode=str(mapping["mode"]),
        backend=str(mapping["backend"]),
        model_name=str(mapping["model_name"]),
        train_manifest=str(mapping["train_manifest"]),
        valid_manifest=str(mapping["valid_manifest"]),
        optimizer_name=str(mapping["optimizer_name"]),
        learning_rate=float(mapping["learning_rate"]),
        weight_decay=float(mapping["weight_decay"]),
        distributed_strategy=str(mapping["distributed_strategy"]),
        precision=str(mapping["precision"]),
        crop_size=int(mapping["crop_size"]),
        ema_decay=float(mapping["ema_decay"]),
        strategy=str(mapping["strategy"]),
        trainable_groups=groups,
        alpha_diffusion=float(mapping["alpha_diffusion"]),
        alpha_distogram=float(mapping["alpha_distogram"]),
        resume_training=_optional_str(mapping["resume_training"]),
        initialize_from_pretrained=_optional_str(mapping["initialize_from_pretrained"]),
        seed=int(mapping["seed"]),
        dataset_version=str(mapping["dataset_version"]),
        output_dir=str(mapping["output_dir"]),
        save_interval=int(mapping["save_interval"]),
        num_gpus=int(mapping["num_gpus"]),
        gpu_model=str(mapping["gpu_model"]),
    )


def validate_training_config(config: TrainingConfig) -> TrainingConfig:
    """Reject mode, optimizer, and weight combinations this release cannot run."""
    if config.mode not in MODES:
        raise ConfigError(f"unknown training mode {config.mode!r}")
    if config.resume_training and config.initialize_from_pretrained:
        raise ConfigError(
            "resume_training and initialize_from_pretrained cannot both be set"
        )
    if config.mode == "pretrain" and config.initialize_from_pretrained:
        raise ConfigError("pretrain does not take initialize_from_pretrained")
    if config.mode in {"finetune", "continue_pretrain"}:
        if not config.resume_training and not config.initialize_from_pretrained:
            raise ConfigError(
                f"{config.mode} requires resume_training or initialize_from_pretrained"
            )
    if config.distributed_strategy != "ddp":
        raise ConfigError("this release accepts distributed_strategy ddp only")
    if config.optimizer_name != "adamw":
        raise ConfigError("this release accepts optimizer_name adamw only")
    if config.precision not in {"bf16", "fp32"}:
        raise ConfigError(f"unsupported precision {config.precision!r}")
    if config.backend != "protenix":
        raise ConfigError("this release only validates the protenix backend")
    if not is_approved_baseline(config.model_name):
        raise ConfigError(
            f"this release trains {APPROVED_BASELINE}; got {config.model_name!r}"
        )
    validate_weight_source(config.model_name)
    if config.initialize_from_pretrained:
        validate_weight_source(config.initialize_from_pretrained)
    if config.resume_training:
        validate_weight_source(config.resume_training)
    validate_trainable_policy(config.trainable_policy())
    return config


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)
