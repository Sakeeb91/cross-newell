from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Grid:
    nx: int
    ny: int
    length_x: float
    length_y: float

    def __post_init__(self) -> None:
        self.dx = self.length_x / self.nx
        self.dy = self.length_y / self.ny
        self.x = np.linspace(0.0, self.length_x, self.nx, endpoint=False)
        self.y = np.linspace(0.0, self.length_y, self.ny, endpoint=False)
        self.xx, self.yy = np.meshgrid(self.x, self.y, indexing="xy")


def make_grid(nx: int, ny: int, length_x: float, length_y: float) -> Grid:
    return Grid(nx=nx, ny=ny, length_x=length_x, length_y=length_y)


def spectral_wavenumbers(nx: int, ny: int, length_x: float, length_y: float) -> tuple[np.ndarray, np.ndarray]:
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=length_x / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=length_y / ny)
    return np.meshgrid(kx, ky, indexing="xy")
