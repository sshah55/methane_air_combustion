"""
Compare v4 (fixed dt) vs v5 (adaptive output) vs v5_beta (solve_ivp) performance.

Runs all versions on the same condition(s), saves:
  - v4_data.csv / v5_data.csv / v5_beta_data.csv  (simulation data for plotting)
  - performance.csv                                 (wall-clock, step count, final state)

Output structure:
  results/comparison/{T}K_{P_atm}atm_phi{phi}/
"""

import sys
import time
import csv
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')

import cantera as ct
import numpy as np
from pathlib import Path
from Homo_ODE_version4 import Homo_Reactor as Reactor_v4
from Homo_ODE_version5 import Homo_Reactor as Reactor_v5
from Homo_ODE_version5_beta import Homo_Reactor as Reactor_v5b

# ---- Conditions to compare ----
conditions = [
    {'T': 1600, 'P_atm': 1,  'phi': 1.0},
]

scheme = "./mechanisms/FFCM2.yaml"
reactor_type = 'const_P'
t_end = 7e-4
solver_params = dict(epsilon=0.01, concentration_threshold=1e-11,
                     matrix_threshold=0.1, relax_idx=5)

def run_version(name, ReactorClass, gas_args, out_dir):
    """Run a single version and return performance dict + elapsed time."""
    scheme, T, P, X, reactor_type = gas_args
    gas = ct.Solution(scheme)
    gas.TPX = T, P, X
    reactor = ReactorClass(gas, reactor_type, **solver_params)

    print(f"  Running {name}...")
    t0 = time.perf_counter()
    reactor.reaction_progress(t_end=t_end)
    elapsed = time.perf_counter() - t0
    n_steps = len(reactor.states.t)
    reactor.to_csv(str(out_dir / f'{name}_data.csv'))

    ch4_idx = gas.species_index('CH4')
    result = {
        'version': name,
        'wall_clock_s': f"{elapsed:.2f}",
        'n_output_steps': n_steps,
        'final_T_K': f"{reactor.states.T[-1]:.4f}",
        'final_CH4_kmol_m3': f"{reactor.states.concentrations[-1][ch4_idx]:.6e}",
    }
    print(f"  {name} done: {n_steps} steps, {elapsed:.2f} s")
    return result, elapsed

# ---- Run comparisons ----
for cond in conditions:
    T = cond['T']
    P = cond['P_atm'] * ct.one_atm
    phi = cond['phi']
    X = f"CH4: {phi:.3f}, O2:{2:.3f}, N2:{2*3.76:.3f}"
    gas_args = (scheme, T, P, X, reactor_type)

    label = f"{T}K_{cond['P_atm']}atm_phi{phi}"
    out_dir = Path(f'results/comparison/{label}')
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Condition: {label}")
    print("=" * 60)

    versions = [
        ('v4',      Reactor_v4),
        ('v5',      Reactor_v5),
        ('v5_beta', Reactor_v5b),
    ]

    results = []
    timings = {}
    for name, cls in versions:
        result, elapsed = run_version(name, cls, gas_args, out_dir)
        result['T_K'] = T
        result['P_atm'] = cond['P_atm']
        result['phi'] = phi
        results.append(result)
        timings[name] = elapsed

    # ---- Save performance CSV ----
    fieldnames = ['version', 'T_K', 'P_atm', 'phi', 'wall_clock_s',
                  'n_output_steps', 'final_T_K', 'final_CH4_kmol_m3']
    perf_path = out_dir / 'performance.csv'
    with open(perf_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # ---- Console summary ----
    print(f"\n  {'Version':<12} {'Time (s)':>10} {'Steps':>8} {'Speedup vs v4':>15}")
    print(f"  {'-'*47}")
    for r in results:
        name = r['version']
        sp = timings['v4'] / timings[name] if timings[name] > 0 else float('inf')
        print(f"  {name:<12} {r['wall_clock_s']:>10} {r['n_output_steps']:>8} {sp:>14.2f}x")
    print(f"\n  Saved to: {out_dir}\n")
