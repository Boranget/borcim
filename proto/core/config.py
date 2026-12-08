"""Projection configuration, validated at startup.

Every constant that shapes the grid lives here: reveal steps, layout weights,
page capacity, per-layer weight mass and the layer data itself.  ``validate``
runs once when the app boots; a configuration that would lose keys or overflow
the grid raises instead of degrading silently at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .grid import CELLS
from .layers import LayerSpec, LayerError, default_layers, validate_layers
from .state import RING_K, REVEAL_STEPS, Layer

# Full page: 收起 + 下一页 + 上一页 occupy three cells.
FULLPAGE_CHROME = 3
FULLPAGE_CANDIDATES = CELLS - FULLPAGE_CHROME


class ConfigError(ValueError):
    """A configuration that cannot be projected."""


@dataclass(frozen=True)
class Config:
    ring_k: int = RING_K
    reveal_steps: tuple[int, ...] = REVEAL_STEPS
    completion_k: int = 3
    fullpage_candidates: int = FULLPAGE_CANDIDATES
    w_prox: float = 1.0
    w_stab: float = 0.20
    w_prior: float = 0.55
    source_mass: Mapping[Layer, float] = field(
        default_factory=lambda: {
            Layer.LETTERS: 0.92,
            Layer.DIGITS: 0.80,
            Layer.SYMBOLS: 0.50,
        }
    )
    layers: Mapping[Layer, LayerSpec] = field(default_factory=default_layers)


def default_config() -> Config:
    return Config()


def validate(config: Config) -> None:
    steps = config.reveal_steps
    if not steps or steps[0] != config.ring_k:
        raise ConfigError("reveal_steps must start at ring_k")
    if list(steps) != sorted(set(steps)):
        raise ConfigError("reveal_steps must be strictly increasing")
    if steps[-1] > CELLS:
        raise ConfigError("reveal_steps may not exceed the grid")
    if config.completion_k < 0:
        raise ConfigError("completion_k must be non-negative")
    if config.fullpage_candidates + FULLPAGE_CHROME > CELLS:
        raise ConfigError("fullpage_candidates does not fit the grid")
    if config.fullpage_candidates < 0:
        raise ConfigError("fullpage_candidates must be non-negative")

    for layer, spec in config.layers.items():
        if spec.sources and config.source_mass.get(layer, 0.0) <= 0:
            raise ConfigError(f"{layer.value}: source layer needs positive source_mass")

    try:
        validate_layers(config.layers)
    except LayerError as exc:
        raise ConfigError(str(exc)) from exc
