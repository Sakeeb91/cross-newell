from __future__ import annotations

import ast
import click

from cross_newell.config import SimulationConfig, VisualizationConfig
from cross_newell.io import SnapshotWriter
from cross_newell.solver import CrossNewellSolver
from cross_newell.visualization import PhaseFieldPlotter, save_animation


def _parse_preset_params(values: tuple[str, ...]) -> dict[str, object]:
    params: dict[str, object] = {}
    for item in values:
        if "=" not in item:
            raise click.BadParameter("Preset parameters must be in key=value form")
        key, value = item.split("=", 1)
        try:
            params[key] = ast.literal_eval(value)
        except Exception:
            params[key] = value
    return params


@click.command()
@click.option("--nx", default=256, show_default=True, help="Number of grid points along x")
@click.option("--ny", default=256, show_default=True, help="Number of grid points along y")
@click.option("--length-x", default=256.0, show_default=True, help="Domain length along x")
@click.option("--length-y", default=256.0, show_default=True, help="Domain length along y")
@click.option("--timestep", default=0.01, show_default=True, help="Time step size")
@click.option("--steps", default=2000, show_default=True, help="Number of integration steps")
@click.option("--output-every", default=20, show_default=True, help="Store a state every n steps")
@click.option(
    "--preset",
    type=click.Choice(["rolls", "targets", "grain_boundary", "noise", "super_triangle"]),
    default="rolls",
)
@click.option("--preset-param", "preset_params", multiple=True, help="Preset override e.g. wavenumber=1.2")
@click.option("--diffusion", nargs=3, type=float, default=(1.0, 0.0, 1.0), show_default=True, help="Diffusion tensor entries (Dxx, Dxy, Dyy)")
@click.option("--nonlinearity", default=1.0, show_default=True, help="Nonlinearity strength toward target wavenumber")
@click.option("--target-wavenumber", default=1.0, show_default=True, help="Target gradient magnitude")
@click.option("--relaxation-rate", default=0.1, show_default=True, help="Phase relaxation rate")
@click.option("--noise", default=0.02, show_default=True, help="Initial noise amplitude")
@click.option("--noise-decay", default=0.995, show_default=True, help="Noise decay factor per step")
@click.option("--seed", type=int, default=None, help="Random seed")
@click.option("--save-snapshots", is_flag=True, help="Save numpy snapshots every snapshot-interval steps")
@click.option("--snapshot-interval", default=100, show_default=True)
@click.option("--snapshot-dir", default="snapshots", show_default=True)
@click.option("--animate", type=click.Path(), help="Path to save an MP4 animation")
@click.option("--fps", default=30, show_default=True, help="Animation frames per second")
@click.option("--show", is_flag=True, help="Display the final frame interactively")
def main(
    nx: int,
    ny: int,
    length_x: float,
    length_y: float,
    timestep: float,
    steps: int,
    output_every: int,
    preset: str,
    preset_params: tuple[str, ...],
    diffusion: tuple[float, float, float],
    nonlinearity: float,
    target_wavenumber: float,
    relaxation_rate: float,
    noise: float,
    noise_decay: float,
    seed: int | None,
    save_snapshots: bool,
    snapshot_interval: int,
    snapshot_dir: str,
    animate: str | None,
    fps: int,
    show: bool,
) -> None:
    sim_config = SimulationConfig(
        nx=nx,
        ny=ny,
        length_x=length_x,
        length_y=length_y,
        timestep=timestep,
        steps=steps,
        output_every=output_every,
        diffusion_tensor=diffusion,
        nonlinearity_strength=nonlinearity,
        target_wavenumber=target_wavenumber,
        relaxation_rate=relaxation_rate,
        noise_amplitude=noise,
        noise_decay=noise_decay,
        preset=preset,
        preset_parameters=_parse_preset_params(preset_params),
        seed=seed,
        save_snapshots=save_snapshots,
        snapshot_interval=snapshot_interval,
        snapshot_dir=snapshot_dir,
    )

    solver = CrossNewellSolver(sim_config)
    plotter = PhaseFieldPlotter(sim_config, VisualizationConfig())

    writer = None
    if save_snapshots:
        from pathlib import Path

        writer = SnapshotWriter(Path(snapshot_dir))

    states = []
    for state in solver.run():
        states.append(state)
        if save_snapshots and state.step % sim_config.snapshot_interval == 0 and writer is not None:
            writer.write(state)

    if animate:
        anim = plotter.animate(states)
        save_animation(anim, animate, fps)

    if show and states:
        import matplotlib.pyplot as plt

        plotter.plot_field(states[-1].theta, title=f"t = {states[-1].time:.2f}")
        plt.show()


if __name__ == "__main__":
    main()
