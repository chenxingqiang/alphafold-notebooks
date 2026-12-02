"""Backend names this package will accept, including the ones it refuses."""

from __future__ import annotations

from typing import Any

from training.backends.alphafold3 import refuse as refuse_alphafold3
from training.backends.base import BackendNotImplemented
from training.backends.boltz import refuse as refuse_boltz
from training.backends.protenix.adapter import ProtenixBackend


def create_backend(name: str, **kwargs: Any) -> ProtenixBackend:
    key = name.strip().lower()
    if key == "protenix":
        return ProtenixBackend(**kwargs)
    if key in {"alphafold3", "af3"}:
        refuse_alphafold3()
    if key in {"boltz", "boltz-1", "boltz2", "boltz-2"}:
        refuse_boltz(key)
    raise BackendNotImplemented(f"unknown structure backend: {name}")
