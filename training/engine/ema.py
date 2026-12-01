"""Exponential moving average over a flat parameter snapshot.

The snapshot is a name-to-float mapping so the update rule can be tested
without a GPU module. WP2 applies the same rule to a real ``state_dict``.
"""

from __future__ import annotations


class Ema:
    def __init__(self, decay: float) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.shadow: dict[str, float] | None = None

    def update(self, values: dict[str, float]) -> dict[str, float]:
        if self.shadow is None:
            self.shadow = {key: float(value) for key, value in values.items()}
            return dict(self.shadow)
        if set(values) != set(self.shadow):
            raise ValueError("EMA parameter names changed between updates")
        self.shadow = {
            key: self.decay * self.shadow[key] + (1.0 - self.decay) * float(values[key])
            for key in self.shadow
        }
        return dict(self.shadow)
