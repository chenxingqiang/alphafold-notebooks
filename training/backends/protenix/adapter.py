"""Protenix training-step skeleton.

The real module is constructed in WP2. This file records the call shape and
fails closed when the pinned checkout is not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from training.backends.base import (
    StructureBatch,
    TrainStepResult,
    build_train_step_kwargs,
)
from training.data.policy import validate_weight_source
from training.engine.optimizer import TrainablePolicy, apply_trainable_policy

UPSTREAM_COMMIT = "85767b811c40ed46e73a9b39519cf6bfca8701ba"
SUBMODULE_PATH = "protenix/ref-src/protenix-official"
INSTALL_HINT = (
    "Protenix is not installed. Initialize the pinned submodule "
    f"{SUBMODULE_PATH} at {UPSTREAM_COMMIT} and install that checkout in the "
    "training environment. This skeleton does not construct the full model."
)


class ProtenixNotInstalled(RuntimeError):
    """The pinned Protenix package cannot be imported."""


class ProtenixModelNotLoaded(RuntimeError):
    """Import succeeded, or was injected, but no full model is loaded."""


def pinned_checkout() -> Path:
    """Repository path of the gitlink, whether or not its dependencies import."""
    return Path(__file__).resolve().parents[3] / SUBMODULE_PATH


def import_protenix_training_api() -> dict[str, Any]:
    """Import the symbols WP2 will call. Failure names the pinned commit.

    The pinned checkout is put on ``sys.path`` when it is present. Import still
    fails closed until that checkout's runtime, including torch, is installed.
    This function does not construct the model.
    """
    checkout = pinned_checkout()
    if checkout.is_dir():
        checkout_path = str(checkout)
        if checkout_path not in sys.path:
            sys.path.insert(0, checkout_path)
    try:
        from protenix.model.loss import ProtenixLoss
        from protenix.model.protenix import Protenix
    except ImportError as exc:
        detail = INSTALL_HINT
        if checkout.is_dir():
            detail += f" Pinned checkout exists at {checkout}, import failed: {exc}."
        raise ProtenixNotInstalled(detail) from exc
    return {"Protenix": Protenix, "ProtenixLoss": ProtenixLoss}


class ProtenixBackend:
    """Adapter around ``Protenix.forward`` and ``ProtenixLoss.forward``.

    ``loss_fn`` is called with the upstream keyword names ``feat_dict``,
    ``pred_dict``, ``label_dict``, and ``mode``. Tests inject both callables.
    The default path does not instantiate the network.
    """

    def __init__(
        self,
        importer: Callable[[], Any] | None = None,
        model: Any = None,
        loss_fn: Any = None,
    ) -> None:
        self._importer = importer or import_protenix_training_api
        self._model = model
        self._loss_fn = loss_fn

    def training_step(self, batch: StructureBatch, step: int) -> TrainStepResult:
        self._import_upstream()
        if self._model is None or self._loss_fn is None:
            raise ProtenixModelNotLoaded(
                "Protenix is importable, but this release does not construct the full "
                "model. WP2 loads weights before training_step runs."
            )
        kwargs = build_train_step_kwargs(batch, step)
        prediction, label, log = self._model(**kwargs)
        loss, components = self._loss_fn(
            feat_dict=kwargs["input_feature_dict"],
            pred_dict=prediction,
            label_dict=label,
            mode="train",
        )
        # The logged loss is numeric. WP2 applies ``backward`` to the tensor
        # returned by the loss module before this conversion.
        return TrainStepResult(
            loss=_as_float(loss),
            loss_components={key: _as_float(value) for key, value in dict(components).items()},
            label_dict=label,
            log_dict=log,
        )

    def load_pretrained(self, path: str, model_name: str) -> None:
        """Reject forbidden weights before touching the package."""
        validate_weight_source(model_name)
        validate_weight_source(path)
        self._import_upstream()
        raise ProtenixModelNotLoaded(
            "Weight loading is part of WP2. The source check passed, and the full "
            "model was not constructed."
        )

    def apply_trainable_policy(self, policy: TrainablePolicy) -> None:
        if self._model is None or not hasattr(self._model, "named_parameters"):
            raise ProtenixModelNotLoaded("no Protenix module is loaded")
        apply_trainable_policy(self._model, policy)

    def capture_state(self) -> dict[str, Any]:
        return {
            "backend": "protenix",
            "upstream_commit": UPSTREAM_COMMIT,
            "model_loaded": self._model is not None,
        }

    def _import_upstream(self) -> Any:
        try:
            return self._importer()
        except ProtenixNotInstalled:
            raise
        except ImportError as exc:
            raise ProtenixNotInstalled(INSTALL_HINT) from exc


def _as_float(value: Any) -> float:
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)
