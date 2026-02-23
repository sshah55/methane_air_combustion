"""
Verification script: test Homo_ODE_version5 (adaptive dt)
on a single condition (1600K, 1atm, phi=1.0).

Prints wall-clock time and output step count, and saves CSV.
"""

import sys
import time
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')

import cantera as ct
import numpy as np
from pathlib import Path
from Homo_ODE_version5 import Homo_Reactor

# ---- Parameters ----
scheme = "./mechanisms/FFCM2.yaml"
T = 1600
P = 1 * ct.one_atm
phi = 1.3
X = f"CH4: {phi:.3f}, O2:{2:.3f}, N2:{2*3.76:.3f}"
reactor_type = 'const_P'
t_end = 7e-4

out_dir = Path('results/verification')
out_dir.mkdir(parents=True, exist_ok=True)

# ---- Run ----
gas = ct.Solution(scheme)
gas.TPX = T, P, X

reactor = Homo_Reactor(gas, reactor_type, epsilon=0.01,
                       concentration_threshold=1e-11, matrix_threshold=0.1, relax_idx=5)

print("=" * 60)
print("Running VERSION 5 (adaptive dt)...")
print("=" * 60)
t0 = time.perf_counter()
reactor.reaction_progress(t_end=t_end)
elapsed = time.perf_counter() - t0
n_steps = len(reactor.states.t)

csv_path = out_dir / f'v5_{T}K_{P:.0f}Pa_phi{phi}.csv'
reactor.to_csv(str(csv_path))

# ---- Summary ----
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Output steps: {n_steps}")
print(f"Wall-clock:   {elapsed:.2f} s")
print(f"Saved to:     {csv_path}")
