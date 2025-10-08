from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .config import SimulationConfig
from .grid import make_grid
from .initial_conditions import preset_phase

Array = np.ndarray


@dataclass
class SimulationState:
    theta: Array
    step: int
    time: float


class CrossNewellSolver:
    """Finite-difference solver for the Cross-Newell phase diffusion equation."""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.grid = make_grid(config.nx, config.ny, config.length_x, config.length_y)
        self.rng = np.random.default_rng(config.seed)
        self.diffusion_tensor = config.diffusion_tensor
        self.noise_amplitude = config.noise_amplitude

    def initialize(self) -> Array:
        base = preset_phase(self.grid, self.config.preset, **self.config.preset_parameters)
        if self.config.noise_amplitude > 0:
            base = base + 0.1 * self.rng.standard_normal(size=base.shape)
        return base

    def run(
        self,
        initial: Array | None = None,
        *,
        callback: Callable[[SimulationState], None] | None = None,
    ) -> Iterable[SimulationState]:
        theta = initial.copy() if initial is not None else self.initialize()
        dt = self.config.timestep
        for step in range(1, self.config.steps + 1):
            theta = self._rk2_step(theta, dt)
            if self.config.clamp_phase:
                theta = np.clip(theta, *self.config.clamp_range)
            if step % self.config.output_every == 0:
                state = SimulationState(theta=theta.copy(), step=step, time=step * dt)
                if callback is not None:
                    callback(state)
                yield state
            self._decay_noise()

    def _rk2_step(self, theta: Array, dt: float) -> Array:
        k1 = self._rhs(theta)
        theta_tmp = theta + dt * k1
        k2 = self._rhs(theta_tmp)
        return theta + 0.5 * dt * (k1 + k2)

    def _rhs(self, theta: Array) -> Array:
        grid = self.grid
        dx = grid.dx
        dy = grid.dy

        theta_x = (np.roll(theta, -1, axis=1) - np.roll(theta, 1, axis=1)) / (2.0 * dx)
        theta_y = (np.roll(theta, -1, axis=0) - np.roll(theta, 1, axis=0)) / (2.0 * dy)

        dxx, dxy, dyy = self.diffusion_tensor
        jx = dxx * theta_x + dxy * theta_y
        jy = dxy * theta_x + dyy * theta_y

        div_jx = (np.roll(jx, -1, axis=1) - np.roll(jx, 1, axis=1)) / (2.0 * dx)
        div_jy = (np.roll(jy, -1, axis=0) - np.roll(jy, 1, axis=0)) / (2.0 * dy)
        diffusion_term = div_jx + div_jy

        grad_sq = theta_x ** 2 + theta_y ** 2
        wavenumber_term = self.config.target_wavenumber ** 2 - grad_sq
        nonlinear_term = self.config.nonlinearity_strength * wavenumber_term

        relaxation_term = -self.config.relaxation_rate * (theta - theta.mean())

        rhs = diffusion_term + nonlinear_term + relaxation_term

        if self.noise_amplitude > 0.0:
            rhs += self.noise_amplitude * self.rng.standard_normal(theta.shape)

        return rhs

    def _decay_noise(self) -> None:
        if self.config.noise_decay < 1.0:
            self.noise_amplitude *= self.config.noise_decay
