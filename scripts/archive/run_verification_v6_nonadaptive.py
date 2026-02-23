"""
Run v6 non-adaptive (full chemistry, solve_ivp BDF) on a single condition,
save CSV, and generate diagnostic plots.
"""

import sys
import time
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts')

import cantera as ct
import numpy as np
from pathlib import Path
from Homo_ODE_version6 import Homo_Reactor
from postprocess import plot_sim

# ---- Parameters ----
scheme = "./mechanisms/FFCM2.yaml"
T = 1600
P_atm = 1
P = P_atm * ct.one_atm
phi = 1.0
X = f"CH4: {phi:.3f}, O2:{2:.3f}, N2:{2*3.76:.3f}"
reactor_type = 'const_P'
t_end = 7e-4
dt = 1e-8

out_dir = Path('results/verification_v6_nonadaptive')
out_dir.mkdir(parents=True, exist_ok=True)

# ---- Run ----
gas = ct.Solution(scheme)
gas.TPX = T, P, X

reactor = Homo_Reactor(gas, reactor_type, epsilon=0.01,
                       concentration_threshold=1e-11, matrix_threshold=0.1,
                       relax_idx=5, dt=dt)

print("=" * 60)
print("Running VERSION 6 (non-adaptive, full chemistry, solve_ivp BDF)...")
print(f"Condition: {T}K, {P_atm}atm, phi={phi}")
print("=" * 60)
t0 = time.perf_counter()
reactor.reaction_progress(t_end=t_end)
elapsed = time.perf_counter() - t0
n_steps = len(reactor.states.t)

csv_path = out_dir / f'v6_nonadaptive_{T}K_{P_atm}atm_phi{phi}.csv'
reactor.to_csv(str(csv_path))

# ---- Summary ----
ch4_idx = gas.species_index('CH4')
final_T = reactor.states.T[-1]
final_CH4 = reactor.states.concentrations[-1][ch4_idx]

print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Output steps: {n_steps}")
print(f"Wall-clock:   {elapsed:.2f} s")
print(f"Final T:      {final_T:.4f} K")
print(f"Final CH4:    {final_CH4:.6e} kmol/m^3")
print(f"Saved to:     {csv_path}")

# ---- Plot ----
print("\nGenerating plots...")
plot_sim(str(csv_path), show=True)
