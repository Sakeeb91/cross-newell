from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cross_newell.config import SimulationConfig
from cross_newell.solver import CrossNewellSolver


def test_solver_produces_output():
    cfg = SimulationConfig(nx=32, ny=32, steps=5, output_every=1, diffusion_tensor=(1.0, 0.0, 1.0))
    solver = CrossNewellSolver(cfg)
    states = list(solver.run())
    assert len(states) == cfg.steps
    assert states[-1].theta.shape == (cfg.ny, cfg.nx)
    assert np.isfinite(states[-1].theta).all()
