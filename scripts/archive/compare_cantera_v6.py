"""
Compare Cantera native reactor vs v6 adaptive chemistry performance.

Runs Cantera's IdealGasConstPressureReactor and v6 adaptive_reaction_progress
on the same condition, saves simulation data and performance summary.

Output structure:
  results/comparison_cantera_v6/{T}K_{P_atm}atm_phi{phi}/
    cantera_data.csv, v6_data.csv
    v6_switch_off.csv, v6_switch_on.csv
    performance.csv
"""

import sys
import time
import csv
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')

import cantera as ct
import numpy as np
import pandas as pd
from pathlib import Path
from Homo_ODE_version6 import Homo_Reactor as Reactor_v6

# ---- Condition ----
T = 1600
P_atm = 1
P = P_atm * ct.one_atm
phi = 1.0
scheme = "./mechanisms/FFCM2.yaml"
t_end = 7e-4
dt = 1e-8

solver_params = dict(epsilon=0.01, concentration_threshold=1e-11,
                     matrix_threshold=0.1, relax_idx=5)
adaptive_params = dict(step_batch=1000, full_progress_steps=10,
                       track_switch_off=True)

label = f"{T}K_{P_atm}atm_phi{phi}"
out_dir = Path(f'results/comparison_cantera_v6/{label}')
out_dir.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print(f"Baseline vs v6 Adaptive Comparison: {label}")
print("=" * 60)

results = []

# ---- Cantera native reactor ----
gas_ct = ct.Solution(scheme)
gas_ct.TP = T, P
gas_ct.set_equivalence_ratio(phi, 'CH4', 'O2:1, N2:3.76')

r_ct = ct.IdealGasConstPressureReactor(gas_ct, clone=False)
sim = ct.ReactorNet([r_ct])

delta_T_max = 20.0
r_ct.set_advance_limit('temperature', delta_T_max)

states_ct = ct.SolutionArray(gas_ct, extra=['t'])

print(f"\nRunning baseline (Cantera native reactor)...")
t0 = time.perf_counter()
while sim.time < t_end:
    sim.advance(sim.time + dt)
    states_ct.append(r_ct.phase.state, t=sim.time)
elapsed_ct = time.perf_counter() - t0
n_ct = len(states_ct.t)

# Save Cantera data CSV
concentrations_ct = np.array(states_ct.concentrations)
species_output = np.char.add(states_ct.species_names, " [kmol/m^3]")
titles = np.hstack((['t [s]', 'P [Pa]', 'T [K]', 'rho [kg/m^3]'], species_output))
data_ct = np.hstack((
    np.array(states_ct.t).reshape(-1, 1),
    np.array(states_ct.P).reshape(-1, 1),
    np.array(states_ct.T).reshape(-1, 1),
    np.array(states_ct.D).reshape(-1, 1),
    concentrations_ct
))
df_ct = pd.DataFrame(data_ct, columns=titles)
df_ct.to_csv(str(out_dir / 'cantera_data.csv'), index=False)

ch4_idx = gas_ct.species_index('CH4')
results.append({
    'version': 'baseline',
    'T_K': T,
    'P_atm': P_atm,
    'phi': phi,
    'wall_clock_s': f"{elapsed_ct:.2f}",
    'n_output_steps': n_ct,
    'n_batches': 'N/A',
    'final_T_K': f"{states_ct.T[-1]:.4f}",
    'final_CH4_kmol_m3': f"{states_ct.concentrations[-1][ch4_idx]:.6e}",
})
print(f"Baseline done: {n_ct} steps, {elapsed_ct:.2f} s")

# ---- v6 adaptive chemistry ----
gas6 = ct.Solution(scheme)
gas6.TP = T, P
gas6.set_equivalence_ratio(phi, 'CH4', 'O2:1, N2:3.76')
r6 = Reactor_v6(gas6, 'const_P', **solver_params)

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
print(f"\n{'=' * 60}")
print(f"SUMMARY")
print(f"{'=' * 60}")
print(f"  {'Version':<10} {'Time (s)':>10} {'Steps':>8} {'Batches':>9} {'Final T':>10} {'Final CH4':>14}")
print(f"  {'-'*63}")
for r in results:
    print(f"  {r['version']:<10} {r['wall_clock_s']:>10} {r['n_output_steps']:>8} {str(r['n_batches']):>9} {r['final_T_K']:>10} {r['final_CH4_kmol_m3']:>14}")
print(f"\n  Saved to: {out_dir}")
