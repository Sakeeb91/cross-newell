from __future__ import annotations

import math

from cross_newell.config import SimulationConfig, VisualizationConfig
from cross_newell.solver import CrossNewellSolver
from cross_newell.visualization import PhaseFieldPlotter, collect_states


def main() -> None:
    cfg = SimulationConfig(
        nx=256,
        ny=256,
        length_x=192.0,
        length_y=192.0,
        timestep=0.01,
        steps=1500,
        output_every=30,
        diffusion_tensor=(1.0, 0.15, 1.0),
        nonlinearity_strength=1.2,
        target_wavenumber=1.4,
        relaxation_rate=0.08,
        noise_amplitude=0.005,
        preset="super_triangle",
        preset_parameters={
            "wavenumber": 1.1,
            "amplitude_ratio": 0.6,
            "harmonic_multiplier": 2.0,
            "phase_offset": math.pi / 3.0,
        },
    )

    solver = CrossNewellSolver(cfg)
    states = collect_states(solver.run())

    plotter = PhaseFieldPlotter(
        cfg,
        VisualizationConfig(colormap="turbo", show_gradients=False, figsize=(6.5, 6.5), dpi=150),
    )
    fig = plotter.plot_field(states[-1].theta, title="Super-triangle pattern")
    fig.savefig("super_triangle.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
