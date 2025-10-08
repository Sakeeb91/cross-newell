from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .solver import SimulationState


@dataclass
class SnapshotWriter:
    directory: Path

    def __post_init__(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, state: SimulationState) -> Path:
        filename = f"theta_{state.step:06d}.npy"
        path = self.directory / filename
        np.save(path, state.theta)
        return path


@dataclass
class SnapshotReader:
    directory: Path

    def iter_states(self) -> Iterator[np.ndarray]:
        for path in sorted(self.directory.glob("theta_*.npy")):
            yield np.load(path)
