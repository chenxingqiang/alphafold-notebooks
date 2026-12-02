"""AlphaFold 3 is not a native structure-training backend in this release."""

from training.backends.base import BackendNotImplemented


def refuse() -> None:
    raise BackendNotImplemented(
        "alphafold3 is registered as a future structure backend and has no native "
        "training step. finetuning/af3 remains the weight and LoRA layer."
    )
