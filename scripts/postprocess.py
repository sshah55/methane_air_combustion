"""
Postprocessing script: load a simulation CSV and generate diagnostic plots.

Usage:
    python scripts/postprocess.py <csv_path>

Example:
    python scripts/postprocess.py results/verification_v6_nonadaptive/v6_nonadaptive_1600K_101325atm_phi1.0.csv

Produces a multi-panel PNG saved next to the CSV file.
"""

import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---- Species groups ----
MAJOR = ['CH4', 'O2', 'H2O', 'CO2', 'N2']
RADICALS = ['H', 'OH', 'O', 'HO2', 'H2O2']
SMALL_STABLE = ['H2', 'CO', 'CH2O', 'C2H2', 'C2H4', 'C2H6']


def load_csv(csv_path):
    """Read simulation CSV and return DataFrame with clean column mapping."""
    df = pd.read_csv(csv_path)
    return df


def find_species_col(df, species_name):
    """Return the column name for a species, or None if not present."""
    col = f"{species_name} [kmol/m^3]"
    if col in df.columns:
        return col
    # fallback: bare name (Cantera native CSVs)
    if species_name in df.columns:
        return species_name
    return None


def available_species(df, group):
    """Filter a species group to only those present in the DataFrame."""
    return [(sp, find_species_col(df, sp)) for sp in group if find_species_col(df, sp) is not None]


def detect_time_col(df):
    """Detect the time column name."""
    for candidate in ['t [s]', 't', 'time']:
        if candidate in df.columns:
            return candidate
    raise KeyError("Cannot find a time column in CSV")


def detect_all_species(df):
    """Return list of (species_name, col_name) for every species column."""
    species = []
    for col in df.columns:
        if col.endswith(' [kmol/m^3]'):
            name = col.replace(' [kmol/m^3]', '')
            species.append((name, col))
        elif col not in ('t [s]', 't', 'time', 'P [Pa]', 'T [K]',
                         'rho [kg/m^3]', 'P', 'T', 'rho_kg_m3',
                         'mole_density_kmol_m3'):
            species.append((col, col))
    return species


def plot_sim(csv_path, show=True):
    df = load_csv(csv_path)
    t_col = detect_time_col(df)
    t = df[t_col].values
    t_ms = t * 1e3  # convert to ms for readability

    csv_path = Path(csv_path)
    title = csv_path.stem

    # Determine which panels we can make
    has_T = 'T [K]' in df.columns or 'T' in df.columns
    has_P = 'P [Pa]' in df.columns or 'P' in df.columns
    major = available_species(df, MAJOR)
    radicals = available_species(df, RADICALS)
    small_stable = available_species(df, SMALL_STABLE)

    # Collect all remaining species not in the named groups
    named = set(sp for sp, _ in major + radicals + small_stable)
    all_sp = detect_all_species(df)
    other = [(sp, col) for sp, col in all_sp if sp not in named and sp != 'N2']

    # Panel layout: T&P, major, radicals, small stable, other (if any)
    n_panels = 1 + bool(major) + bool(radicals) + bool(small_stable) + bool(other)
    fig, axes = plt.subplots(n_panels, 1, figsize=(11, 3.2 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    ax_idx = 0

    # ---- Panel 1: Temperature (and pressure on twin axis) ----
    ax_T = axes[ax_idx]
    T_col = 'T [K]' if 'T [K]' in df.columns else 'T'
    if has_T:
        ax_T.plot(t_ms, df[T_col], color='C3', linewidth=1.2)
        ax_T.set_ylabel('Temperature (K)', color='C3')
        ax_T.tick_params(axis='y', labelcolor='C3')

    if has_P:
        P_col = 'P [Pa]' if 'P [Pa]' in df.columns else 'P'
        ax_P = ax_T.twinx()
        ax_P.plot(t_ms, df[P_col] / 101325, color='C0', linewidth=1.0, alpha=0.7)
        ax_P.set_ylabel('Pressure (atm)', color='C0')
        ax_P.tick_params(axis='y', labelcolor='C0')

    ax_T.set_title('Thermodynamic State')
    ax_T.grid(True, alpha=0.3)
    ax_idx += 1

    # ---- Panel 2: Major species ----
    if major:
        ax = axes[ax_idx]
        for sp, col in major:
            if sp == 'N2':
                continue
            ax.plot(t_ms, df[col], label=sp, linewidth=1.1)
        ax.set_ylabel('Concentration (kmol/m$^3$)')
        ax.set_title('Major Species')
        ax.legend(loc='best', fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        ax_idx += 1

    # ---- Panel 3: Radicals ----
    if radicals:
        ax = axes[ax_idx]
        for sp, col in radicals:
            ax.plot(t_ms, df[col], label=sp, linewidth=1.1)
        ax.set_ylabel('Concentration (kmol/m$^3$)')
        ax.set_title('Radicals')
        ax.legend(loc='best', fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        ax_idx += 1

    # ---- Panel 4: Small stable intermediates ----
    if small_stable:
        ax = axes[ax_idx]
        for sp, col in small_stable:
            ax.plot(t_ms, df[col], label=sp, linewidth=1.1)
        ax.set_ylabel('Concentration (kmol/m$^3$)')
        ax.set_title('Stable Intermediates')
        ax.legend(loc='best', fontsize=8, ncol=3)
        ax.grid(True, alpha=0.3)
        ax_idx += 1

    # ---- Panel 5: All other species (log scale) ----
    if other:
        ax = axes[ax_idx]
        for sp, col in other:
            vals = df[col].values
            if np.any(vals > 0):
                ax.semilogy(t_ms, np.clip(vals, 1e-30, None), label=sp, linewidth=0.7, alpha=0.8)
        ax.set_ylabel('Concentration (kmol/m$^3$)')
        ax.set_title(f'Remaining Species ({len(other)} species, log scale)')
        ax.legend(loc='best', fontsize=5, ncol=5)
        ax.grid(True, alpha=0.3)
        ax_idx += 1

    axes[-1].set_xlabel('Time (ms)')
    fig.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()

    # Save next to the CSV
    png_path = csv_path.with_suffix('.png')
    fig.savefig(png_path, dpi=150)
    print(f"Saved plot to: {png_path}")

    if show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Postprocess simulation CSV data.')
    parser.add_argument('csv', help='Path to simulation CSV file')
    parser.add_argument('--no-show', action='store_true', help='Save plot without displaying')
    args = parser.parse_args()

    plot_sim(args.csv, show=not args.no_show)
