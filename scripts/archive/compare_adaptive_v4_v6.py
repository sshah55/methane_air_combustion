"""
Compare v4 vs v6 adaptive chemistry performance.

Runs adaptive_reaction_progress on both versions at a single condition,
saves simulation data and switch-off tracking CSVs, plus performance summary.

Output structure:
  results/comparison_adaptive/{T}K_{P_atm}atm_phi{phi}/
    v4_data.csv, v6_data.csv
    v4_switch_off.csv, v6_switch_off.csv
    v4_switch_on.csv, v6_switch_on.csv
    performance.csv
"""

import sys
import time
import csv
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')

import cantera as ct
import numpy as np
from pathlib import Path
from Homo_ODE_version4 import Homo_Reactor as Reactor_v4
from Homo_ODE_version6 import Homo_Reactor as Reactor_v6

# ---- Condition ----
T = 1600
P_atm = 1
P = P_atm * ct.one_atm
phi = 1.0
X = f"CH4: {phi:.3f}, O2:{2:.3f}, N2:{2*3.76:.3f}"
scheme = "./mechanisms/FFCM2.yaml"
reactor_type = 'const_P'
t_end = 7e-4

solver_params = dict(epsilon=0.01, concentration_threshold=1e-11,
                     matrix_threshold=0.1, relax_idx=5)
adaptive_params = dict(step_batch=1000, full_progress_steps=10,
                       track_switch_off=True)

label = f"{T}K_{P_atm}atm_phi{phi}"
out_dir = Path(f'results/comparison_adaptive/{label}')
out_dir.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print(f"Adaptive Chemistry Comparison: {label}")
print("=" * 60)

results = []

# ---- v4 ----
gas4 = ct.Solution(scheme)
gas4.TPX = T, P, X
r4 = Reactor_v4(gas4, reactor_type, **solver_params)

print(f"\nRunning v4 adaptive chemistry...")
t0 = time.perf_counter()
r4.adaptive_reaction_progress(t_end, **adaptive_params)
elapsed4 = time.perf_counter() - t0
n4 = len(r4.states.t)

r4.to_csv(str(out_dir / 'v4_data.csv'))
r4.track_switch_off_to_csv(str(out_dir / 'v4_switch_off.csv'))
r4.track_switch_on_to_csv(str(out_dir / 'v4_switch_on.csv'))

ch4_idx = gas4.species_index('CH4')
results.append({
    'version': 'v4',
    'T_K': T,
    'P_atm': P_atm,
    'phi': phi,
    'wall_clock_s': f"{elapsed4:.2f}",
    'n_output_steps': n4,
    'n_batches': len(r4.track_switch_off),
    'final_T_K': f"{r4.states.T[-1]:.4f}",
    'final_CH4_kmol_m3': f"{r4.states.concentrations[-1][ch4_idx]:.6e}",
})
print(f"v4 done: {n4} steps, {len(r4.track_switch_off)} batches, {elapsed4:.2f} s")

# ---- v6 ----
gas6 = ct.Solution(scheme)
gas6.TPX = T, P, X
r6 = Reactor_v6(gas6, reactor_type, **solver_params)

print(f"\nRunning v6 adaptive chemistry...")
t0 = time.perf_counter()
r6.adaptive_reaction_progress(t_end, **adaptive_params)
elapsed6 = time.perf_counter() - t0
n6 = len(r6.states.t)

r6.to_csv(str(out_dir / 'v6_data.csv'))
r6.track_switch_off_to_csv(str(out_dir / 'v6_switch_off.csv'))
r6.track_switch_on_to_csv(str(out_dir / 'v6_switch_on.csv'))

results.append({
    'version': 'v6',
    'T_K': T,
    'P_atm': P_atm,
    'phi': phi,
    'wall_clock_s': f"{elapsed6:.2f}",
    'n_output_steps': n6,
    'n_batches': len(r6.track_switch_off),
    'final_T_K': f"{r6.states.T[-1]:.4f}",
    'final_CH4_kmol_m3': f"{r6.states.concentrations[-1][ch4_idx]:.6e}",
})
print(f"v6 done: {n6} steps, {len(r6.track_switch_off)} batches, {elapsed6:.2f} s")

# ---- Save performance CSV ----
fieldnames = ['version', 'T_K', 'P_atm', 'phi', 'wall_clock_s',
              'n_output_steps', 'n_batches', 'final_T_K', 'final_CH4_kmol_m3']
perf_path = out_dir / 'performance.csv'
with open(perf_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

# ---- Console summary ----
speedup = elapsed4 / elapsed6 if elapsed6 > 0 else float('inf')
print(f"\n{'=' * 60}")
print(f"SUMMARY")
print(f"{'=' * 60}")
print(f"  {'Version':<10} {'Time (s)':>10} {'Steps':>8} {'Batches':>9} {'Speedup':>10}")
print(f"  {'-'*49}")
for r in results:
    name = r['version']
    sp = elapsed4 / float(r['wall_clock_s']) if float(r['wall_clock_s']) > 0 else float('inf')
    print(f"  {name:<10} {r['wall_clock_s']:>10} {r['n_output_steps']:>8} {r['n_batches']:>9} {sp:>9.2f}x")
print(f"\n  Saved to: {out_dir}")
