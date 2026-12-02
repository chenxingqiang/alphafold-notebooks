"""Width ladder anchored at the published Protenix-v1 parameter count.

``estimate_parameter_count`` is a planning score. It reproduces 368,480,000 at
the public defaults (``c_z=128``, ``c_m=64``, 48 Pairformer blocks, ``c_s=384``)
and increases when those widths increase. It is not a substitute for counting
parameters of an instantiated module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from training.configs.yaml_util import load_yaml

PUBLISHED_V1_PARAMETERS = 368_480_000
_ANCHOR_C_Z = 128
_ANCHOR_C_M = 64
_ANCHOR_BLOCKS = 48
_ANCHOR_C_S = 384


@dataclass(frozen=True)
class ScaleRung:
    rung_id: str
    model_name: str
    c_z: int
    c_m: int
    c_s: int
    pairformer_blocks: int
    target_parameters: int
    official_parameters: int | None
    distributed: str
    weight_policy: str


def load_ladder(path: str | Path) -> tuple[ScaleRung, ...]:
    document = load_yaml(Path(path).read_text(encoding="utf-8"))
    rungs = []
    for item in document["rungs"]:
        official = item["official_parameters"]
        rungs.append(
            ScaleRung(
                rung_id=item["id"],
                model_name=item["model_name"],
                c_z=int(item["c_z"]),
                c_m=int(item["c_m"]),
                c_s=int(item["c_s"]),
                pairformer_blocks=int(item["pairformer_blocks"]),
                target_parameters=int(item["target_parameters"]),
                official_parameters=None if official is None else int(official),
                distributed=item["distributed"],
                weight_policy=item["weight_policy"],
            )
        )
    return tuple(rungs)


def estimate_parameter_count(
    c_z: int,
    c_m: int,
    pairformer_blocks: int,
    c_s: int = _ANCHOR_C_S,
) -> int:
    """Anchor-scaled score. The S0 point is the published 368.48M count."""
    base = _width_score(_ANCHOR_C_Z, _ANCHOR_C_M, _ANCHOR_BLOCKS, _ANCHOR_C_S)
    score = _width_score(c_z, c_m, pairformer_blocks, c_s)
    return (PUBLISHED_V1_PARAMETERS * score) // base


def _width_score(c_z: int, c_m: int, pairformer_blocks: int, c_s: int) -> int:
    return pairformer_blocks * c_z * c_z + 1000 * c_m * c_z + c_s * 100
