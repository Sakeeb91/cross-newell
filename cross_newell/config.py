from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple


DiffusionTensor = Tuple[float, float, float]
PresetName = Literal["rolls", "targets", "grain_boundary", "noise", "super_triangle"]
PresetParameters = dict[str, object]


@dataclass
class SimulationConfig:
    """Container for simulation parameters."""

    nx: int = 256
    ny: int = 256
    length_x: float = 256.0
    length_y: float = 256.0
    timestep: float = 0.01
    steps: int = 2000
    output_every: int = 20
    diffusion_tensor: DiffusionTensor = (1.0, 0.0, 1.0)
    nonlinearity_strength: float = 1.0
    target_wavenumber: float = 1.0
    relaxation_rate: float = 0.1
    noise_amplitude: float = 0.01
    noise_decay: float = 0.995
    clamp_phase: bool = True
    clamp_range: Tuple[float, float] = (-3.1415, 3.1415)
    save_snapshots: bool = False
    snapshot_interval: int = 100
    snapshot_dir: str = "snapshots"
    preset: PresetName = "rolls"
    preset_parameters: PresetParameters = field(default_factory=dict)
    seed: int | None = None
    use_numba: bool = False


@dataclass
class VisualizationConfig:
    """Settings for plotting and animation."""

    colormap: str = "twilight"
    show_gradients: bool = False
    gradient_scale: float = 1.0
    figsize: Tuple[float, float] = (6.0, 6.0)
    dpi: int = 120
    animate_interval_ms: int = 50
    show_colorbar: bool = True


DEFAULT_SIMULATION = SimulationConfig()
DEFAULT_VISUALIZATION = VisualizationConfig()
