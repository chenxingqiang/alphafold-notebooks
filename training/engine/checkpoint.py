"""Checkpoint directories that keep resume and pretrained init apart."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.configs.schema import TrainingConfig
from training.configs.yaml_util import dump_yaml
from training.data.policy import is_approved_baseline
from training.errors import ConfigError

REQUIRED_PROVENANCE = (
    "git_commit",
    "upstream_protenix_commit",
    "dataset_version",
    "model_name",
    "parameter_count",
    "seed",
    "step",
)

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
    """Publish exactly the files required by ``bundle.purpose``.

    The directory is assembled in a sibling staging directory and swapped into
    place under an exclusive lock. A symlink destination is refused, and a
    resume checkpoint is not replaced by an older ``global_step``.
    """
    _validate_bundle(bundle)
    destination = Path(directory)
    if destination.is_symlink():
        raise ConfigError(f"{destination} is a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = open(destination.parent / f".{destination.name}.lock", "a+")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        _reject_stale_resume(destination, bundle)
        staging = Path(
            tempfile.mkdtemp(dir=destination.parent, prefix=f".{destination.name}.staging.")
        )
        try:
            _populate_checkpoint(staging, bundle)
            written = {path.name for path in staging.iterdir() if path.is_file()}
            expected = set(checkpoint_files(bundle.purpose))
            if written != expected:
                raise ConfigError(f"wrote {sorted(written)}, expected {sorted(expected)}")
            _publish_directory(staging, destination)
            staging = None
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
    finally:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()


def validate_provenance(provenance: dict[str, Any]) -> None:
    """Require the audit fields recorded in the training-platform design."""
    missing = []
    for key in REQUIRED_PROVENANCE:
        if key not in provenance or provenance[key] is None:
            missing.append(key)
        elif isinstance(provenance[key], str) and not provenance[key].strip():
            missing.append(key)
    if missing:
        raise ConfigError(f"provenance missing {missing}")
    if not is_approved_baseline(str(provenance["model_name"])):
        raise ConfigError(
            f"provenance model_name must be the approved baseline, got {provenance['model_name']!r}"
        )


def _validate_bundle(bundle: CheckpointBundle) -> None:
    checkpoint_files(bundle.purpose)
    validate_provenance(bundle.provenance)
    if bundle.purpose == "initialize_from_pretrained" and bundle.blobs:
        raise ConfigError("initialize_from_pretrained accepts weight files only")
    if bundle.purpose == "resume_training":
        missing = set(RESUME_BLOBS) - set(bundle.blobs)
        if missing:
            raise ConfigError(f"resume_training is missing state blobs: {sorted(missing)}")
        if bundle.training_state is None or bundle.data_manifest is None or bundle.config is None:
            raise ConfigError("resume_training requires training state, manifest, and config")
        if "global_step" not in bundle.training_state:
            raise ConfigError("training_state.global_step is required")


def _reject_stale_resume(destination: Path, bundle: CheckpointBundle) -> None:
    if bundle.purpose != "resume_training" or not destination.exists():
        return
    state_path = destination / "training_state.json"
    if not state_path.is_file() or state_path.is_symlink():
        return
    existing = json.loads(state_path.read_text(encoding="utf-8"))
    old_step = existing.get("global_step")
    new_step = bundle.training_state["global_step"] if bundle.training_state else None
    if isinstance(old_step, int) and isinstance(new_step, int) and new_step < old_step:
        raise ConfigError(f"refusing to replace checkpoint step {old_step} with step {new_step}")


def _populate_checkpoint(destination: Path, bundle: CheckpointBundle) -> None:
    _write_weights(destination / "model.safetensors", bundle.weights)
    _write_weights(destination / "ema.safetensors", bundle.ema_weights)
    if bundle.purpose != "resume_training":
        return
    assert bundle.training_state is not None
    assert bundle.data_manifest is not None
    assert bundle.config is not None
    for key, filename in RESUME_BLOBS.items():
        (destination / filename).write_bytes(bundle.blobs[key])
    _write_json(destination / "training_state.json", bundle.training_state)
    _write_json(destination / "data_manifest.json", bundle.data_manifest)
    _write_json(destination / "provenance.json", bundle.provenance)
    (destination / "config.yaml").write_text(dump_yaml(bundle.config.to_dict()), encoding="utf-8")


def _publish_directory(staging: Path, destination: Path) -> None:
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ConfigError(f"{destination} is a symlink")
    backup: Path | None = None
    if destination.exists():
        backup = Path(
            tempfile.mkdtemp(dir=destination.parent, prefix=f".{destination.name}.backup.")
        )
        os.rmdir(backup)
        os.replace(destination, backup)
    try:
        os.replace(staging, destination)
    except Exception:
        if backup is not None and backup.exists() and not destination.exists():
            os.replace(backup, destination)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup)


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
