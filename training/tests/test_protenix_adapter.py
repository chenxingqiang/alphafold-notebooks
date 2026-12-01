"""Protenix backend skeleton and explicit unimplemented backends."""

import pytest

from training.backends.base import BackendNotImplemented, StructureBatch
from training.backends.protenix.adapter import (
    UPSTREAM_COMMIT,
    ProtenixBackend,
    ProtenixModelNotLoaded,
    ProtenixNotInstalled,
)
from training.backends.registry import create_backend
from training.data.policy import PolicyError


def _batch() -> StructureBatch:
    return StructureBatch(
        input_feature_dict={"feat": 1},
        label_full_dict={"full": 2},
        label_dict={"label": 3},
        symmetric_permutation="perm",
    )


def test_default_backend_reports_the_pinned_commit_when_protenix_is_absent():
    backend = ProtenixBackend()
    with pytest.raises(ProtenixNotInstalled) as caught:
        backend.training_step(_batch(), 0)
    message = str(caught.value)
    assert UPSTREAM_COMMIT in message
    assert "protenix/ref-src/protenix-official" in message


def test_importable_backend_does_not_construct_the_full_model():
    backend = ProtenixBackend(importer=lambda: {"imported": True})
    with pytest.raises(ProtenixModelNotLoaded):
        backend.training_step(_batch(), 1)


def test_injected_model_receives_the_train_contract():
    seen = {}

    class Model:
        def __call__(self, **kwargs):
            seen["kwargs"] = kwargs
            return {"coordinate": 1}, {"coordinate": 2}, {"N_cycle": 1}

    class Loss:
        def __call__(self, *, feat_dict, pred_dict, label_dict, mode):
            seen["loss_args"] = {
                "feat_dict": feat_dict,
                "pred_dict": pred_dict,
                "label_dict": label_dict,
                "mode": mode,
            }
            return 0.25, {"diffusion": 0.25}

    backend = ProtenixBackend(importer=lambda: {}, model=Model(), loss_fn=Loss())
    result = backend.training_step(_batch(), 7)
    assert seen["kwargs"]["mode"] == "train"
    assert seen["kwargs"]["current_step"] == 7
    assert seen["kwargs"]["input_feature_dict"]["feat"] == 1
    assert seen["loss_args"]["mode"] == "train"
    assert seen["loss_args"]["feat_dict"]["feat"] == 1
    assert result.loss == 0.25
    assert result.loss_components["diffusion"] == 0.25
    assert result.label_dict == {"coordinate": 2}
    assert result.log_dict == {"N_cycle": 1}


def test_alphafold3_and_boltz_are_explicitly_unimplemented():
    with pytest.raises(BackendNotImplemented):
        create_backend("alphafold3")
    with pytest.raises(BackendNotImplemented):
        create_backend("boltz")
    backend = create_backend(
        "protenix",
        importer=lambda: (_ for _ in ()).throw(ImportError("missing")),
    )
    assert isinstance(backend, ProtenixBackend)


def test_v2_weight_load_is_rejected_before_import():
    calls = {"count": 0}

    def importer():
        calls["count"] += 1
        return {}

    backend = ProtenixBackend(importer=importer)
    with pytest.raises(PolicyError, match="forbidden"):
        backend.load_pretrained("proprietary.pt", model_name="protenix-v2")
    assert calls["count"] == 0
