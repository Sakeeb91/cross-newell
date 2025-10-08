# Cross-Newell Pattern Simulator

This project provides an interactive Python toolkit for experimenting with the Cross-Newell phase diffusion equation. It can generate rich visualizations and animations of pattern-forming systems (rolls, targets, grain boundaries, and more) on large aspect-ratio domains.

## Key Features
- Modular solver for the Cross-Newell equation with periodic boundary conditions
- Configurable anisotropic diffusion, wavenumber control, and stochastic forcing
- Rich visualization utilities including static plots, gradient overlays, and animations
- Interactive parameter exploration via Jupyter notebooks and ipywidgets
- Command-line runner for batch simulations and asset export

## Getting Started
1. Create a Python 3.10+ virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .[dev]
   ```
2. Launch the interactive notebook:
   ```bash
   jupyter lab notebooks/CrossNewell-demo.ipynb
   ```
3. Or run a batch simulation:
   ```bash
   python -m scripts.simulate --steps 2000 --preset rolls
   ```

   To reproduce super-triangle lattices similar to Faraday wave experiments, try:
   ```bash
   python -m scripts.simulate --preset super_triangle --steps 1500 --target-wavenumber 1.4 --diffusion 1.0 0.15 1.0 --preset-param wavenumber=1.1 --preset-param amplitude_ratio=0.6
   ```

See `docs/plan.md` for the full project plan and roadmap.
