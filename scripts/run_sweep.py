"""
Unified parameter sweep across three solver modes.

Usage:
    python scripts/run_sweep.py --mode v6_nonadaptive
    python scripts/run_sweep.py --mode v4_adaptive
    python scripts/run_sweep.py --mode ct_native
    python scripts/run_sweep.py --mode all
"""

import argparse
import sys
import time
import os
from pathlib import Path

import cantera as ct
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure helpers are importable
# ---------------------------------------------------------------------------
sys.path.append(os.path.join(os.path.dirname(__file__), 'helpers'))

from Homo_ODE_version6 import Homo_Reactor as Homo_Reactor_v6
from Homo_ODE_version4 import Homo_Reactor as Homo_Reactor_v4
from postprocess import plot_sim

# ---------------------------------------------------------------------------
# Sweep conditions (mirrors main.py defaults)
# ---------------------------------------------------------------------------
SCHEME = "./mechanisms/FFCM2.yaml"
T_LIST = [1600, 1700, 1800]           # K
P_LIST = np.array([1, 10, 20])        # atm (converted to Pa below)
PHI_LIST = [0.7, 1.0, 1.3]
T_END = 7e-4                          # s
DT = 1e-8                             # s
REACTOR_TYPE = 'const_P'

# ---------------------------------------------------------------------------
# Runner functions
# ---------------------------------------------------------------------------

def run_v6_nonadaptive(gas, T, P_pa, phi, t_end, dt, out_dir):
    """Full-chemistry solve_ivp BDF solver (version 6)."""
    gas.TPX = T, P_pa, f"CH4:{phi:.3f}, O2:2.000, N2:7.520"
    reactor = Homo_Reactor_v6(gas, REACTOR_TYPE,
                              epsilon=0.01, concentration_threshold=1e-11,
                              dt=dt, matrix_threshold=0.1, relax_idx=5)
    t0 = time.perf_counter()
    states = reactor.reaction_progress(t_end=t_end)
    wall = time.perf_counter() - t0

    csv_path = out_dir / "data.csv"
    reactor.to_csv(str(csv_path))

    n_steps = len(states.t) - 1
    final_T = states.T[-1]
    ch4_idx = gas.species_index('CH4')
    final_CH4 = states.X[-1, ch4_idx]
    return wall, n_steps, final_T, final_CH4


def run_v4_adaptive(gas, T, P_pa, phi, t_end, dt, out_dir):
    """Adaptive-chemistry VODE solver (version 4)."""
    gas.TPX = T, P_pa, f"CH4:{phi:.3f}, O2:2.000, N2:7.520"
    reactor = Homo_Reactor_v4(gas, REACTOR_TYPE,
                              epsilon=0.01, concentration_threshold=1e-11,
                              dt=dt, matrix_threshold=0.1, relax_idx=5)
    t0 = time.perf_counter()
    reactor.adaptive_reaction_progress(t_end=t_end, step_batch=1000,
                                       full_progress_steps=2,
                                       track_switch_off=True)
    wall = time.perf_counter() - t0

    csv_path = out_dir / "data.csv"
    reactor.to_csv(str(csv_path))
    reactor.track_switch_off_to_csv(str(out_dir / "switch_off.csv"))
    reactor.track_switch_on_to_csv(str(out_dir / "switch_on.csv"))

    n_steps = len(reactor.states.t) - 1
    final_T = reactor.states.T[-1]
    ch4_idx = gas.species_index('CH4')
    final_CH4 = reactor.states.X[-1, ch4_idx]
    return wall, n_steps, final_T, final_CH4


def run_ct_native(gas, T, P_pa, phi, t_end, dt, out_dir):
    """Cantera IdealGasConstPressureReactor baseline."""
    gas.TP = T, P_pa
    gas.set_equivalence_ratio(phi, 'CH4', 'O2:1, N2:3.76')

    r = ct.IdealGasConstPressureReactor(gas, clone=False)
    sim = ct.ReactorNet([r])
    delta_T_max = 20.0
    r.set_advance_limit('temperature', delta_T_max)

    states = ct.SolutionArray(gas, extra=['t'])

    t0 = time.perf_counter()
    while sim.time < t_end:
        sim.advance(sim.time + dt)
        states.append(r.phase.state, t=sim.time)
    wall = time.perf_counter() - t0

    # Build CSV in the same format as the ODE solvers
    csv_path = out_dir / "data.csv"
    concentrations = np.array(states.concentrations)
    species_cols = [f"{s} [kmol/m^3]" for s in gas.species_names]
    t_arr = np.array(states.t).reshape(-1, 1)
    P_arr = np.array(states.P).reshape(-1, 1)
    T_arr = np.array(states.T).reshape(-1, 1)
    rho_arr = np.array(states.density).reshape(-1, 1)
    data = np.hstack((t_arr, P_arr, T_arr, rho_arr, concentrations))
    cols = ['t [s]', 'P [Pa]', 'T [K]', 'rho [kg/m^3]'] + species_cols
    df = pd.DataFrame(data, columns=cols)
    df.to_csv(str(csv_path), index=False)

    n_steps = len(states.t)
    final_T = states.T[-1]
    ch4_idx = gas.species_index('CH4')
    final_CH4 = states.X[-1, ch4_idx]
    return wall, n_steps, final_T, final_CH4


# ---------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------
RUNNERS = {
    'v6_nonadaptive': run_v6_nonadaptive,
    'v4_adaptive':    run_v4_adaptive,
    'ct_native':      run_ct_native,
}


def run_sweep(mode):
    """Run the full T x P x phi sweep for a single mode."""
    runner = RUNNERS[mode]
    gas = ct.Solution(SCHEME)
    base = Path(f"results/sweep/{mode}")
    perf_rows = []

    total = len(T_LIST) * len(P_LIST) * len(PHI_LIST)
    count = 0

    for T in T_LIST:
        for P_atm in P_LIST:
            P_pa = P_atm * ct.one_atm
            for phi in PHI_LIST:
                count += 1
                label = f"{T}K_{P_atm:.0f}atm_phi{phi}"
                out_dir = base / label
                out_dir.mkdir(parents=True, exist_ok=True)

                print(f"\n[{count}/{total}] {mode}: {label}")
                wall, n_steps, final_T, final_CH4 = runner(
                    gas, T, P_pa, phi, T_END, DT, out_dir
                )
                print(f"  wall={wall:.2f}s  steps={n_steps}  "
                      f"T_final={final_T:.1f}K  CH4_final={final_CH4:.4e}")

                # Postprocess plot
                csv_path = out_dir / "data.csv"
                try:
                    plot_sim(str(csv_path), show=False)
                except Exception as e:
                    print(f"  [warning] plot failed: {e}")

                perf_rows.append({
                    'condition': label,
                    'mode': mode,
                    'wall_clock_s': wall,
                    'n_steps': n_steps,
                    'T_final_K': final_T,
                    'CH4_final_X': final_CH4,
                })

    # Write per-mode performance summary
    summary_dir = Path("results/sweep")
    summary_dir.mkdir(parents=True, exist_ok=True)
    perf_df = pd.DataFrame(perf_rows)
    perf_path = summary_dir / f"performance_{mode}.csv"
    perf_df.to_csv(str(perf_path), index=False)
    print(f"\nPerformance summary saved to {perf_path}")
    return perf_rows


def main():
    parser = argparse.ArgumentParser(
        description='Run parameter sweep across solver modes.')
    parser.add_argument('--mode', default='all',
                        choices=['v6_nonadaptive', 'v4_adaptive',
                                 'ct_native', 'all'],
                        help='Solver mode to run (default: all)')
    args = parser.parse_args()

    if args.mode == 'all':
        all_rows = []
        for m in ['v6_nonadaptive', 'v4_adaptive', 'ct_native']:
            all_rows.extend(run_sweep(m))
        # Aggregated summary
        df = pd.DataFrame(all_rows)
        df.to_csv("results/sweep/performance_summary.csv", index=False)
        print("\nAggregated summary saved to results/sweep/performance_summary.csv")
    else:
        run_sweep(args.mode)


if __name__ == '__main__':
    main()
