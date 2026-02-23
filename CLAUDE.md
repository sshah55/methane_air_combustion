# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Methane-air combustion research project using **Cantera** for chemical kinetics simulation. Simulates homogeneous reactor models (constant volume, constant pressure, constant T&P) with full and adaptive/reduced chemistry across parameter sweeps of temperature, pressure, and equivalence ratio.

## Running Simulations

### Unified sweep (`run_sweep.py`)

```bash
python scripts/run_sweep.py --mode v6_nonadaptive   # solve_ivp BDF, full chemistry
python scripts/run_sweep.py --mode v4_adaptive       # VODE, adaptive species switching
python scripts/run_sweep.py --mode ct_native         # Cantera IdealGasConstPressureReactor
python scripts/run_sweep.py --mode all               # run all three sequentially
```

Runs the full T x P x phi sweep (27 conditions). Each condition produces:
- `results/sweep/{mode}/{T}K_{P}atm_phi{phi}/data.csv` — simulation data
- `results/sweep/{mode}/{T}K_{P}atm_phi{phi}/data.png` — diagnostic plot
- `results/sweep/{mode}/{T}K_{P}atm_phi{phi}/switch_off.csv` / `switch_on.csv` — (v4_adaptive only)
- `results/sweep/performance_{mode}.csv` — per-mode performance summary
- `results/sweep/performance_summary.csv` — aggregated summary (when `--mode all`)

### Legacy entry point

```bash
python scripts/main.py   # original sweep (v4 ODE or Cantera, toggle in code)
```

### Helper scripts

```bash
python scripts/helpers/run_homo_ode.py          # Standalone ODE simulation run
python scripts/helpers/modify_scheme.py          # Reduce/modify reaction mechanisms
python scripts/helpers/plot_concentration_from_csv.py  # Plot from saved CSV data
python scripts/postprocess.py <csv_path>        # Generate diagnostic plot from CSV
```

## Dependencies

Python 3 with: `cantera`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pyyaml`

## Architecture

### Core Solver: `scripts/helpers/Homo_ODE_version4.py`

`Homo_Reactor` class — the central component. Wraps a `cantera.Solution` object and integrates species mass fraction ODEs using SciPy's VODE solver (BDF method).

**Reactor types:** `const_V`, `const_P` (adiabatic), `const_TP` (isothermal)

**ODE state vector:** `[T, Y₁, Y₂, ..., Yₙ]` (temperature + mass fractions)

**Adaptive chemistry algorithm** (two-policy approach):
1. **Policy I** (`policyI()`): Identifies candidate species for elimination based on low concentration (< `concentration_threshold`) and slow net production rates (bounded by `epsilon`)
2. **Policy II** (`find_adaptive_species()`): Refines candidates using the Jacobian matrix `∂(creation_rates)/∂Cᵢ` to check if switched-off species are truly non-influential (controlled by `matrix_threshold`)

Key tuning parameters: `epsilon` (0.01), `concentration_threshold` (1e-11 kmol/m³), `matrix_threshold` (0.1), `relax_idx` (5, reactivation threshold), max ΔT per step (20K).

### Mechanism Files: `mechanisms/`

- `FFCM2.yaml` — Full Foundational Fuel Chemistry Model v2 (70+ species, 400+ reactions)
- `FFCM2_26.yaml` — Reduced 26-species variant

### Mechanism Modifier: `scripts/helpers/modify_scheme.py`

`scheme_modifier` class for YAML-based mechanism manipulation: species reduction, addition, reaction extraction. Handles reaction arrow types (`<=>`, `<->`, `->`) and third-body notation `(+M)`.

### Data Format

CSV columns: `t [s] | P [Pa] | T [K] | rho [kg/m³] | [Species₁] [kmol/m³] | ... | [Speciesₙ] [kmol/m³]`

Plots are 2-panel PNGs: main species (CH₄, O₂, CO₂, H₂O) and radicals (H, OH, H₂, CO) vs. time.

## Simulation Parameter Defaults

Temperatures: 1600, 1700, 1800 K | Pressures: 1, 10, 20 atm | Equivalence ratios (φ): 0.7, 1.0, 1.3
Simulation time: 7×10⁻⁴ s | Time step: 1×10⁻⁸ s
Fuel: CH₄ with air (O₂ + 3.76 N₂)

## Environment

All simulations require the `ct-env` conda environment (Cantera, NumPy, SciPy).

```bash
conda activate ct-env && python scripts/run_sweep.py --mode v6_nonadaptive
```

**Mechanism files** are in `mechanisms/` — default is `FFCM2.yaml`.

### Archived scripts

Development/comparison scripts from the v4-v6 iteration cycle are in `scripts/archive/`.