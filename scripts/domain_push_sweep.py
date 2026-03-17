"""
Push sweep: runs v4_ss first to find natural t_end via steady state detection,
then runs ct_native and MLP to that same t_end for fair comparison.
"""

import sys
import time
import os
from pathlib import Path
import itertools
import winsound

import cantera as ct
import numpy as np
import pandas as pd
from multiprocessing import Pool
from colorama import Fore, Style, init
init()

sys.path.append(os.path.join(os.path.dirname(__file__), 'helpers'))

from Homo_ODE_version4 import Homo_Reactor as Homo_Reactor_v4
from Homo_ODE_version4_MLP import Homo_Reactor as Homo_Reactor_MLP
from AdaptiveMLP_v1 import AdaptiveMLP, AdaptiveMLPWrapper

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SCHEME        = "./mechanisms/FFCM2.yaml"
DT            = 1e-8
REACTOR_TYPE  = 'const_P'
T_END_MAX     = 1.0  # SS detection will stop well before this

MODEL_DIR     = "model/v1_lr0.001_do0.3_hd512"
WEIGHTS_PATH  = os.path.join(MODEL_DIR, "weights.pth")
X_MEAN_PATH   = os.path.join(MODEL_DIR, "X_mean.npy")
X_STD_PATH    = os.path.join(MODEL_DIR, "X_std.npy")
INPUT_DIM     = 98
OUTPUT_DIM    = 96

COLORS = [
    Fore.RED, Fore.GREEN, Fore.YELLOW, Fore.BLUE,
    Fore.MAGENTA, Fore.CYAN, Fore.WHITE, Fore.LIGHTRED_EX,
    Fore.LIGHTGREEN_EX, Fore.LIGHTYELLOW_EX, Fore.LIGHTBLUE_EX,
    Fore.LIGHTMAGENTA_EX, Fore.LIGHTCYAN_EX
]

# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def run_v4_ss(gas, T, P_pa, phi, t_end, dt, out_dir):
    gas.TPX = T, P_pa, f"CH4:{phi:.3f}, O2:2.000, N2:7.520"
    reactor = Homo_Reactor_v4(gas, REACTOR_TYPE,
                               epsilon=0.01, concentration_threshold=1e-11,
                               dt=dt, matrix_threshold=0.1, relax_idx=5)
    t0 = time.perf_counter()
    reactor.adaptive_reaction_progress_ss(t_end=t_end, step_batch=1000,
                                          full_progress_steps=2,
                                          track_switch_off=True, window=1000)
    wall = time.perf_counter() - t0
    reactor.to_csv(str(out_dir / "data.csv"))
    reactor.track_switch_off_to_csv(str(out_dir / "switch_off.csv"))
    reactor.track_switch_on_to_csv(str(out_dir / "switch_on.csv"))
    final_T   = reactor.states.T[-1]
    final_t   = reactor.states.t[-1]
    ch4_idx   = gas.species_index('CH4')
    final_CH4 = reactor.states.X[-1, ch4_idx]
    return wall, final_t, final_T, final_CH4


def run_ct(gas, T, P_pa, phi, t_end, dt, out_dir):
    gas.TP = T, P_pa
    gas.set_equivalence_ratio(phi, 'CH4', 'O2:1, N2:3.76')
    r   = ct.IdealGasConstPressureReactor(gas, clone=False)
    sim = ct.ReactorNet([r])
    r.set_advance_limit('temperature', 20.0)
    states = ct.SolutionArray(gas, extra=['t'])
    t0 = time.perf_counter()
    while sim.time < t_end:
        sim.advance(sim.time + dt)
        states.append(r.phase.state, t=sim.time)
    wall = time.perf_counter() - t0
    concentrations = np.array(states.concentrations)
    species_cols   = [f"{s} [kmol/m^3]" for s in gas.species_names]
    df = pd.DataFrame(
        np.hstack((states.t.reshape(-1,1), states.P.reshape(-1,1),
                   states.T.reshape(-1,1), states.density.reshape(-1,1),
                   concentrations)),
        columns=['t [s]', 'P [Pa]', 'T [K]', 'rho [kg/m^3]'] + species_cols
    )
    df.to_csv(str(out_dir / "data.csv"), index=False)
    final_T   = states.T[-1]
    ch4_idx   = gas.species_index('CH4')
    final_CH4 = states.X[-1, ch4_idx]
    return wall, final_T, final_CH4


def run_mlp(gas, T, P_pa, phi, t_end, dt, wrapper, out_dir):
    gas.TPX = T, P_pa, f"CH4:{phi:.3f}, O2:2.000, N2:7.520"
    reactor = Homo_Reactor_MLP(gas, REACTOR_TYPE,
                                epsilon=0.01, concentration_threshold=1e-11,
                                dt=dt, matrix_threshold=0.1, relax_idx=5)
    t0 = time.perf_counter()
    reactor.adaptive_reaction_progress_MLP(t_end=t_end, wrapper=wrapper,
                                           step_batch=1000,
                                           full_progress_steps=2,
                                           track_switch_off=True)
    wall = time.perf_counter() - t0
    reactor.to_csv(str(out_dir / "data.csv"))
    final_T   = reactor.states.T[-1]
    ch4_idx   = gas.species_index('CH4')
    final_CH4 = reactor.states.X[-1, ch4_idx]
    return wall, final_T, final_CH4


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def run_condition(args):
    T, P, phi, worker_id = args
    color  = COLORS[worker_id % len(COLORS)]
    P_pa   = P * ct.one_atm
    label  = f"T={T}K, P={P}atm, φ={phi}"

    v4_dir  = Path(f"results/push_sweep/v4_ss/T{T}_P{P_pa:.0f}Pa_phi{phi}")
    ct_dir  = Path(f"results/push_sweep/ct/T{T}_P{P_pa:.0f}Pa_phi{phi}")
    mlp_dir = Path(f"results/push_sweep/mlp/T{T}_P{P_pa:.0f}Pa_phi{phi}")
    for d in [v4_dir, ct_dir, mlp_dir]:
        d.mkdir(parents=True, exist_ok=True)

    wrapper = AdaptiveMLPWrapper(
        weights_path=WEIGHTS_PATH,
        mean_path=X_MEAN_PATH,
        std_path=X_STD_PATH,
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM
    )

    print(f"{color}[Worker {worker_id}] Starting v4_ss: {label}{Style.RESET_ALL}")
    gas = ct.Solution(SCHEME)
    wall_v4, t_end_ss, final_T_v4, final_CH4_v4 = run_v4_ss(gas, T, P_pa, phi, T_END_MAX, DT, v4_dir)
    print(f"{color}[Worker {worker_id}] v4_ss done — Wall: {wall_v4:.2f}s, SS at t={t_end_ss:.4e}s, Final T: {final_T_v4:.1f}K{Style.RESET_ALL}")

    print(f"{color}[Worker {worker_id}] Starting CT: {label}, t_end={t_end_ss:.4e}s{Style.RESET_ALL}")
    gas = ct.Solution(SCHEME)
    wall_ct, final_T_ct, final_CH4_ct = run_ct(gas, T, P_pa, phi, t_end_ss, DT, ct_dir)
    print(f"{color}[Worker {worker_id}] CT done — Wall: {wall_ct:.2f}s, Final T: {final_T_ct:.1f}K{Style.RESET_ALL}")

    print(f"{color}[Worker {worker_id}] Starting MLP: {label}, t_end={t_end_ss:.4e}s{Style.RESET_ALL}")
    gas = ct.Solution(SCHEME)
    wall_mlp, final_T_mlp, final_CH4_mlp = run_mlp(gas, T, P_pa, phi, t_end_ss, DT, wrapper, mlp_dir)
    print(f"{color}[Worker {worker_id}] MLP done — Wall: {wall_mlp:.2f}s, Final T: {final_T_mlp:.1f}K{Style.RESET_ALL}")

    err_T_ct  = abs(final_T_ct  - final_T_v4) / final_T_v4 * 100
    err_T_mlp = abs(final_T_mlp - final_T_v4) / final_T_v4 * 100
    err_CH4_ct  = abs(final_CH4_ct  - final_CH4_v4) / (final_CH4_v4 + 1e-10) * 100
    err_CH4_mlp = abs(final_CH4_mlp - final_CH4_v4) / (final_CH4_v4 + 1e-10) * 100

    print(f"{color}[Worker {worker_id}] {label} errors vs v4_ss:")
    print(f"  CT  — T: {err_T_ct:.3f}%, CH4: {err_CH4_ct:.3f}%")
    print(f"  MLP — T: {err_T_mlp:.3f}%, CH4: {err_CH4_mlp:.3f}%{Style.RESET_ALL}")

    return {
        "T": T, "P": P, "phi": phi,
        "wall_v4": wall_v4, "wall_ct": wall_ct, "wall_mlp": wall_mlp,
        "t_end_ss": t_end_ss,
        "final_T_v4": final_T_v4, "final_T_ct": final_T_ct, "final_T_mlp": final_T_mlp,
        "err_T_ct": err_T_ct, "err_T_mlp": err_T_mlp,
        "err_CH4_ct": err_CH4_ct, "err_CH4_mlp": err_CH4_mlp,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_push_sweep_parallel():
    T_list   = [1800, 2500]
    P_list   = [1, 50]
    phi_list = [1.0, 2.0]

    conditions = [(T, P, phi, i) for i, (T, P, phi) in
                  enumerate(itertools.product(T_list, P_list, phi_list))]

    with Pool(processes=8) as pool:
        results = pool.starmap(run_condition, conditions)

    df = pd.DataFrame(results)
    df.to_csv("results/push_sweep/summary.csv", index=False)
    print("\nSummary saved to results/push_sweep/summary.csv")
    print(df.to_string(index=False))


if __name__ == "__main__":
    try:
        run_push_sweep_parallel()
        winsound.Beep(1000, 1000)
    except Exception as e:
        winsound.Beep(1000, 1000)
        raise e