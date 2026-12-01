"""Checkpoint directories that keep resume and pretrained init apart."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.configs.schema import TrainingConfig
from training.configs.yaml_util import dump_yaml
from training.errors import ConfigError

RESUME_FILES = (
    "model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "ema.safetensors",
    "training_state.json",
    "rng_state.pt",
    "sampler_state.pt",
    "config.yaml",
    "data_manifest.json",
    "provenance.json",
)
PRETRAINED_FILES = (
    "model.safetensors",
    "ema.safetensors",
)
RESUME_BLOBS = {
    "optimizer": "optimizer.pt",
    "scheduler": "scheduler.pt",
    "rng": "rng_state.pt",
    "sampler": "sampler_state.pt",
}


@dataclass
class CheckpointBundle:
    purpose: str
    provenance: dict[str, Any]
    training_state: dict[str, Any] | None
    data_manifest: dict[str, Any] | None
    config: TrainingConfig | None
    weights: dict[str, list[float]]
    ema_weights: dict[str, list[float]]
    blobs: dict[str, bytes]


def checkpoint_files(purpose: str) -> tuple[str, ...]:
    if purpose == "resume_training":
        return RESUME_FILES
    if purpose == "initialize_from_pretrained":
        return PRETRAINED_FILES
    raise ConfigError(f"unknown checkpoint purpose {purpose!r}")


def write_checkpoint(directory: str | Path, bundle: CheckpointBundle) -> None:
    """Write exactly the files required by ``bundle.purpose``.

    Optimizer, scheduler, RNG, and sampler blobs stay opaque until WP2 fills
    them with real state. Passing those blobs to a pretrained-init directory
    is rejected so the two operations cannot be substituted for each other.
    """
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    if bundle.purpose == "initialize_from_pretrained" and bundle.blobs:
        raise ConfigError("initialize_from_pretrained accepts weight files only")
    if bundle.purpose == "resume_training":
        missing = set(RESUME_BLOBS) - set(bundle.blobs)
        if missing:
            raise ConfigError(f"resume_training is missing state blobs: {sorted(missing)}")
        if bundle.training_state is None or bundle.data_manifest is None or bundle.config is None:
            raise ConfigError("resume_training requires training state, manifest, and config")

    _write_weights(destination / "model.safetensors", bundle.weights)
    _write_weights(destination / "ema.safetensors", bundle.ema_weights)
    if bundle.purpose == "resume_training":
        assert bundle.training_state is not None
        assert bundle.data_manifest is not None
        assert bundle.config is not None
        for key, filename in RESUME_BLOBS.items():
            (destination / filename).write_bytes(bundle.blobs[key])
        _write_json(destination / "training_state.json", bundle.training_state)
        _write_json(destination / "data_manifest.json", bundle.data_manifest)
        _write_json(destination / "provenance.json", bundle.provenance)
        (destination / "config.yaml").write_text(dump_yaml(bundle.config.to_dict()), encoding="utf-8")

    written = {path.name for path in destination.iterdir() if path.is_file()}
    expected = set(checkpoint_files(bundle.purpose))
    if written != expected:
        raise ConfigError(f"wrote {sorted(written)}, expected {sorted(expected)}")


def read_provenance(directory: str | Path) -> dict[str, Any]:
    return json.loads((Path(directory) / "provenance.json").read_text(encoding="utf-8"))


def read_training_state(directory: str | Path) -> dict[str, Any]:
    return json.loads((Path(directory) / "training_state.json").read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_weights(path: Path, arrays: dict[str, list[float]]) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    payload = {key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()}
    save_file(payload, str(path))
