from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from .config import SimulationConfig, VisualizationConfig
from .solver import SimulationState


@dataclass
class PhaseFieldPlotter:
    sim_config: SimulationConfig
    vis_config: VisualizationConfig

    def plot_field(self, theta: np.ndarray, *, title: str | None = None) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.vis_config.figsize, dpi=self.vis_config.dpi)
        im = ax.imshow(
            theta,
            cmap=self.vis_config.colormap,
            origin="lower",
            extent=(0, self.sim_config.length_x, 0, self.sim_config.length_y),
        )
        if self.vis_config.show_colorbar:
            fig.colorbar(im, ax=ax, shrink=0.8, label="phase")
        if title:
            ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if self.vis_config.show_gradients:
            self._overlay_gradient(ax, theta)
        return fig

    def plot_with_gradient(self, theta: np.ndarray, *, stride: int = 4) -> plt.Figure:
        original_show = self.vis_config.show_gradients
        self.vis_config.show_gradients = True
        fig = self.plot_field(theta)
        self.vis_config.show_gradients = original_show
        return fig

    def _overlay_gradient(self, ax: plt.Axes, theta: np.ndarray, stride: int = 4) -> None:
        dx = self.sim_config.length_x / self.sim_config.nx
        dy = self.sim_config.length_y / self.sim_config.ny
        theta_x = (np.roll(theta, -1, axis=1) - np.roll(theta, 1, axis=1)) / (2.0 * dx)
        theta_y = (np.roll(theta, -1, axis=0) - np.roll(theta, 1, axis=0)) / (2.0 * dy)
        x = np.linspace(0, self.sim_config.length_x, self.sim_config.nx, endpoint=False)
        y = np.linspace(0, self.sim_config.length_y, self.sim_config.ny, endpoint=False)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        ax.quiver(
            xx[::stride, ::stride],
            yy[::stride, ::stride],
            theta_x[::stride, ::stride],
            theta_y[::stride, ::stride],
            color="white",
            alpha=0.6,
            scale=self.vis_config.gradient_scale * 50,
            width=0.002,
        )

    def animate(self, states: Sequence[SimulationState], *, interval_ms: int | None = None) -> FuncAnimation:
        if not states:
            raise ValueError("States sequence is empty")
        interval = interval_ms or self.vis_config.animate_interval_ms
        fig, ax = plt.subplots(figsize=self.vis_config.figsize, dpi=self.vis_config.dpi)
        im = ax.imshow(
            states[0].theta,
            cmap=self.vis_config.colormap,
            origin="lower",
            extent=(0, self.sim_config.length_x, 0, self.sim_config.length_y),
            animated=True,
        )
        if self.vis_config.show_colorbar:
            fig.colorbar(im, ax=ax, shrink=0.8, label="phase")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        def update(frame: int):
            state = states[frame]
            im.set_array(state.theta)
            ax.set_title(f"t = {state.time:.2f}")
            return (im,)

        anim = FuncAnimation(fig, update, frames=len(states), interval=interval, blit=True)
        return anim


def save_animation(anim: FuncAnimation, path: str, fps: int = 30) -> None:
    anim.save(path, fps=fps)


def collect_states(generator: Iterable[SimulationState], limit: int | None = None) -> list[SimulationState]:
    states: list[SimulationState] = []
    for idx, state in enumerate(generator):
        states.append(state)
        if limit is not None and idx + 1 >= limit:
            break
    return states
