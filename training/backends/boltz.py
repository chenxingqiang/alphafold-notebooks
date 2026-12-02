"""Boltz is not a native structure-training backend in this release."""

from training.backends.base import BackendNotImplemented


def refuse(name: str = "boltz") -> None:
    raise BackendNotImplemented(
        f"{name} is registered as a future structure backend and has no native training step"
    )
