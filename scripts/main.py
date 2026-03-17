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
import winsound

import cantera as ct
import numpy as np
import pandas as pd
from multiprocessing import Pool
import itertools
from colorama import Fore, Style, init
init()
# ---------------------------------------------------------------------------
# Ensure helpers are importable
# ---------------------------------------------------------------------------
sys.path.append(os.path.join(os.path.dirname(__file__), 'helpers'))

from Homo_ODE_version6 import Homo_Reactor as Homo_Reactor_v6
from Homo_ODE_version4 import Homo_Reactor as Homo_Reactor_v4
from Homo_ODE_version4_MLP import Homo_Reactor as Homo_Reactor_ss
from postprocess import *

# ---------------------------------------------------------------------------
# Sweep conditions (mirrors main.py defaults)
# ---------------------------------------------------------------------------
SCHEME = "./mechanisms/FFCM2.yaml"
T_LIST = [1600, 1700, 1800]           # K
P_LIST = np.array([1, 10, 20])        # atm (converted to Pa below)
PHI_LIST = [0.7, 1.0, 1.3]
T_END = 14e-4                          # s
DT = 1e-8                             # s
REACTOR_TYPE = 'const_P'
COLORS = [
    Fore.RED, Fore.GREEN, Fore.YELLOW, Fore.BLUE, 
    Fore.MAGENTA, Fore.CYAN, Fore.WHITE, Fore.LIGHTRED_EX,
    Fore.LIGHTGREEN_EX, Fore.LIGHTYELLOW_EX, Fore.LIGHTBLUE_EX,
    Fore.LIGHTMAGENTA_EX, Fore.LIGHTCYAN_EX
]
# ---------------------------------------------------------------------------
# Runner functions
# ---------------------------------------------------------------------------

def v6_nonadaptive(gas, T, P_pa, phi, t_end, dt, out_dir):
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


def v4_adaptive(gas, T, P_pa, phi, t_end, dt, out_dir):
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


def ct_native(gas, T, P_pa, phi, t_end, dt, out_dir):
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


def v4_adaptive_ss(gas, T, P_pa, phi, t_end, dt, out_dir):
    """Adaptive-chemistry VODE solver (version 4)."""
    gas.TPX = T, P_pa, f"CH4:{phi:.3f}, O2:2.000, N2:7.520"
    reactor = Homo_Reactor_ss(gas, REACTOR_TYPE,
                              epsilon=0.01, concentration_threshold=1e-11,
                              dt=dt, matrix_threshold=0.1, relax_idx=5)
    t0 = time.perf_counter()
    reactor.adaptive_reaction_progress_ss(t_end=t_end, step_batch=1000,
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



# ---------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------
RUNNERS = {
    'v6_nonadaptive': v6_nonadaptive,
    'v4_adaptive':    v4_adaptive,
    'ct_native':      ct_native,
    'v4_adaptive_ss': v4_adaptive_ss
}




def run_sweep():
    T_list = [1200, 1400, 1600, 1800, 1900, 2000, 2100, 2200]
    P_list = [1,10,20]
    phi_list = [0.5, 0.7, 1.0, 1.3, 1.5]

    for T in T_list:
        for P in P_list:
            P_pa = P * ct.one_atm
            for phi in phi_list:
                gas = ct.Solution("./mechanisms/FFCM2.yaml")
                print(f"Running T={T}K, P={P_pa:.0f}Pa, φ={phi}")
                out_dir = Path(f"results/training data/adaptive_v4/T{T}_P{P_pa:.0f}Pa_phi{phi}")
                out_dir.mkdir(parents=True, exist_ok=True)
                wall, n_steps, final_T, final_CH4 = v4_adaptive(
                    gas, T, P_pa, phi, T_END, DT, out_dir
                )
                print(f"  Wall time: {wall:.2f}s, Steps: {n_steps}, Final T: {final_T:.1f}K, Final CH4: {final_CH4:.3e}")

def run_ss_parallel(T, P, phi, worker_id):
    color = COLORS[worker_id % len(COLORS)]
    gas = ct.Solution("./mechanisms/FFCM2.yaml")
    print(f"{color}Running T={T}K, P={P*ct.one_atm:.0f}Pa, φ={phi}{Style.RESET_ALL}")
    out_dir = Path(f"results/training data/adaptive_v4_ss/T{T}_P{P*ct.one_atm:.0f}Pa_phi{phi}")
    out_dir.mkdir(parents=True, exist_ok=True)
    wall, n_steps, final_T, final_CH4 = v4_adaptive_ss(
        gas, T, P*ct.one_atm, phi, T_END, DT, out_dir
    )
    print(f"{color}  Done T={T}K, P={P}atm, φ={phi} — Wall: {wall:.2f}s, Final T: {final_T:.1f}K{Style.RESET_ALL}")


def run_ss_sweep_parallel():
    T_list = [1200, 1400, 1600, 1800, 1900, 2000, 2100, 2200]
    P_list = [1,10,20]
    phi_list = [0.5, 0.7, 1.0, 1.3, 1.5]

    conditions = [(T, P, phi, i) for i, (T, P, phi) in 
                  enumerate(itertools.product(T_list, P_list, phi_list))]
    with Pool(processes=12) as pool:
        pool.starmap(run_ss_parallel, conditions)



def run_v4_adaptive_ss():
    T = 1400
    P = 1
    phi = 1.0
    gas = ct.Solution("./mechanisms/FFCM2.yaml")
    out_dir = Path(f"results/training data/adaptive_v4_ss/T{T}_P{P*ct.one_atm:.0f}Pa_phi{phi}")
    out_dir.mkdir(parents=True, exist_ok=True)
    wall, n_steps, final_T, final_CH4 = v4_adaptive_ss(
        gas, T, P*ct.one_atm, phi, T_END, DT, out_dir
    )
    print(f"  Wall time: {wall:.2f}s, Steps: {n_steps}, Final T: {final_T:.1f}K, Final CH4: {final_CH4:.3e}")
    winsound.Beep(1000, 1000)
    # ss_plot(T, P, phi)

def run_v4_adaptive():
    T = 1400
    P = 1
    phi = 1.0
    gas = ct.Solution("./mechanisms/FFCM2.yaml")
    out_dir = Path(f"results/training data/adaptive_v4/T{T}_P{P*ct.one_atm:.0f}Pa_phi{phi}")
    out_dir.mkdir(parents=True, exist_ok=True)
    wall, n_steps, final_T, final_CH4 = v4_adaptive(
        gas, T, P*ct.one_atm, phi, T_END, DT, out_dir
    )
    print(f"  Wall time: {wall:.2f}s, Steps: {n_steps}, Final T: {final_T:.1f}K, Final CH4: {final_CH4:.3e}")
    winsound.Beep(1000, 1000)
    adaptive_plot(T, P, phi)
                

if __name__ == '__main__':
    try:
        run_ss_sweep_parallel()
        winsound.Beep(1000, 1000)
    except Exception as e:
        winsound.Beep(1000, 1000)    
        raise e
