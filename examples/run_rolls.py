from __future__ import annotations

from cross_newell.config import SimulationConfig, VisualizationConfig
from cross_newell.solver import CrossNewellSolver
from cross_newell.visualization import PhaseFieldPlotter, collect_states


def main() -> None:
    cfg = SimulationConfig(
        nx=192,
        ny=192,
        length_x=192.0,
        length_y=192.0,
        timestep=0.01,
        steps=1200,
        output_every=30,
        diffusion_tensor=(1.0, 0.2, 1.0),
        nonlinearity_strength=0.8,
        target_wavenumber=1.1,
        preset="rolls",
        noise_amplitude=0.03,
    )
    solver = CrossNewellSolver(cfg)
    states = collect_states(solver.run())
    plotter = PhaseFieldPlotter(cfg, VisualizationConfig(show_gradients=True, gradient_scale=0.8))
    fig = plotter.plot_with_gradient(states[-1].theta)
    fig.suptitle("Cross-Newell rolls example")


if __name__ == "__main__":
    main()
