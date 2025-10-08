from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from cross_newell.config import SimulationConfig
from cross_newell.solver import CrossNewellSolver


@pytest.mark.parametrize(
    "preset,preset_parameters",
    [
        ("rolls", {}),
        ("targets", {"wavenumber": 1.2}),
        ("grain_boundary", {"wavenumber_left": 1.0, "wavenumber_right": 1.1}),
        ("noise", {"amplitude": 0.2, "seed": 0}),
        ("super_triangle", {"wavenumber": 1.1, "amplitude_ratio": 0.5}),
    ],
)
def test_solver_produces_output(preset, preset_parameters):
    cfg = SimulationConfig(
        nx=32,
        ny=32,
        steps=5,
        output_every=1,
        diffusion_tensor=(1.0, 0.0, 1.0),
        preset=preset,
        preset_parameters=preset_parameters,
    )
    solver = CrossNewellSolver(cfg)
    states = list(solver.run())
    assert len(states) == cfg.steps
    assert states[-1].theta.shape == (cfg.ny, cfg.nx)
    assert np.isfinite(states[-1].theta).all()
