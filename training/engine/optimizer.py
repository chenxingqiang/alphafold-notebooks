"""Freeze parameters before AdamW sees them.

Protenix ``get_adamw`` ignores ``finetune_params_with_substring``. Callers here
set ``requires_grad`` first, build per-substring learning rates, and only then
construct AdamW.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from training.errors import ConfigError

STRATEGIES = frozenset({"full", "selective", "confidence_only"})


@dataclass(frozen=True)
class TrainablePolicy:
    strategy: str
    learning_rate: float
    weight_decay: float
    groups: tuple[tuple[str, float], ...] = ()
    alpha_diffusion: float = 1.0
    alpha_distogram: float = 1.0


def validate_trainable_policy(policy: TrainablePolicy) -> None:
    if policy.strategy == "lora":
        raise ConfigError(
            "LoRA is outside this structure-training contract; use finetuning/modules/lora.py"
        )
    if policy.strategy not in STRATEGIES:
        raise ConfigError(f"unknown trainable strategy {policy.strategy!r}")
    if policy.strategy == "confidence_only":
        if policy.alpha_diffusion != 0.0 or policy.alpha_distogram != 0.0:
            raise ConfigError(
                "confidence_only requires alpha_diffusion and alpha_distogram to be 0"
            )
    if policy.strategy == "selective" and not policy.groups:
        raise ConfigError("selective training requires at least one parameter group")
    if policy.strategy == "selective" and any(not pattern.strip() for pattern, _ in policy.groups):
        raise ConfigError("selective training patterns must be non-empty")


def apply_trainable_policy(model: Any, policy: TrainablePolicy) -> None:
    """Set ``requires_grad`` from the strategy. This does not build an optimizer."""
    validate_trainable_policy(policy)
    for name, param in model.named_parameters():
        if policy.strategy == "full":
            param.requires_grad = True
        elif policy.strategy == "selective":
            param.requires_grad = _matching_group(name, policy) is not None
        else:
            param.requires_grad = "confidence" in name


def build_adamw_param_groups(model: Any, policy: TrainablePolicy) -> list[dict[str, Any]]:
    """Return AdamW groups containing only parameters that require gradients.

    ``selective`` uses the first matching pattern and that pattern's learning
    rate. Within a group, tensors with ``dim >= 2`` take ``weight_decay`` and
    the rest take zero.
    """
    validate_trainable_policy(policy)
    buckets: dict[tuple[int, float, float], dict[str, Any]] = {}
    order: list[tuple[int, float, float]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        matched = _matching_group(name, policy)
        if policy.strategy == "selective" and matched is None:
            continue
        learning_rate = matched[1] if matched is not None else policy.learning_rate
        group_index = matched[0] if matched is not None else 0
        weight_decay = policy.weight_decay if param.dim() >= 2 else 0.0
        key = (group_index, learning_rate, weight_decay)
        if key not in buckets:
            buckets[key] = {
                "params": [],
                "names": [],
                "lr": learning_rate,
                "weight_decay": weight_decay,
            }
            order.append(key)
        buckets[key]["params"].append(param)
        buckets[key]["names"].append(name)
    return [buckets[key] for key in order]


def build_adamw_optimizer(model: Any, policy: TrainablePolicy) -> Any:
    """Construct ``torch.optim.AdamW`` from :func:`build_adamw_param_groups`."""
    import torch

    groups = []
    for group in build_adamw_param_groups(model, policy):
        groups.append(
            {
                "params": group["params"],
                "lr": group["lr"],
                "weight_decay": group["weight_decay"],
            }
        )
    if not groups:
        raise ConfigError("AdamW received no trainable parameters")
    return torch.optim.AdamW(groups, lr=policy.learning_rate)


def _matching_group(name: str, policy: TrainablePolicy) -> tuple[int, float] | None:
    if policy.strategy != "selective":
        return None
    for index, (pattern, learning_rate) in enumerate(policy.groups):
        if pattern in name:
            return index, learning_rate
    return None
