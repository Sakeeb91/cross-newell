from __future__ import annotations

from typing import Callable
import numpy as np

from .config import PresetName
from .grid import Grid


def random_phase(grid: Grid, amplitude: float = 0.5, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    phase = amplitude * rng.standard_normal((grid.ny, grid.nx))
    return phase


def rolls(grid: Grid, wavenumber: float = 1.0, orientation: float = 0.0) -> np.ndarray:
    kx = wavenumber * np.cos(orientation)
    ky = wavenumber * np.sin(orientation)
    return np.cos(kx * grid.xx + ky * grid.yy)


def targets(grid: Grid, wavenumber: float = 1.0, center: tuple[float, float] | None = None) -> np.ndarray:
    cx, cy = center if center else (0.5 * grid.length_x, 0.5 * grid.length_y)
    r = np.sqrt((grid.xx - cx) ** 2 + (grid.yy - cy) ** 2)
    return np.cos(wavenumber * r)


def grain_boundary(grid: Grid, wavenumber_left: float = 1.0, wavenumber_right: float = 1.2, tilt: float = 0.15) -> np.ndarray:
    mid = grid.length_x / 2.0
    left = np.cos(wavenumber_left * (np.cos(tilt) * grid.xx + np.sin(tilt) * grid.yy))
    right = np.cos(
        wavenumber_right
        * (np.cos(-tilt) * (grid.xx - mid) + np.sin(-tilt) * grid.yy)
    )
    phase = np.where(grid.xx < mid, left, right)
    return phase


PRESET_BUILDERS: dict[PresetName, Callable[[Grid, dict], np.ndarray]] = {
    "rolls": lambda g, params: rolls(g, **{k: v for k, v in params.items() if k in {"wavenumber", "orientation"}}),
    "targets": lambda g, params: targets(
        g,
        **{k: v for k, v in params.items() if k in {"wavenumber", "center"}},
    ),
    "grain_boundary": lambda g, params: grain_boundary(
        g,
        **{
            k: v
            for k, v in params.items()
            if k in {"wavenumber_left", "wavenumber_right", "tilt"}
        },
    ),
    "noise": lambda g, params: random_phase(
        g,
        **{k: v for k, v in params.items() if k in {"amplitude", "seed"}},
    ),
}


def preset_phase(grid: Grid, name: PresetName, **params) -> np.ndarray:
    builder = PRESET_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown preset '{name}'")
    return builder(grid, params)
