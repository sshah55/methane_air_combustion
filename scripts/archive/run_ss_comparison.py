"""Compare wall-clock time with and without steady state checking."""

import sys
import time
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')

import cantera as ct
from Homo_ODE_version6 import Homo_Reactor

scheme = "./mechanisms/FFCM2.yaml"
T = 1600
P = 1 * ct.one_atm
phi = 1.3
X = f"CH4: {phi:.3f}, O2:{2:.3f}, N2:{2*3.76:.3f}"
reactor_type = 'const_P'
t_end = 7e-4

# ---- Without steady state ----
gas1 = ct.Solution(scheme)
gas1.TPX = T, P, X
r1 = Homo_Reactor(gas1, reactor_type, epsilon=0.01,
                   concentration_threshold=1e-11, matrix_threshold=0.1, relax_idx=5)

print("=" * 60)
print("Without steady state checking...")
print("=" * 60)
t0 = time.perf_counter()
r1.reaction_progress(t_end=t_end)
elapsed1 = time.perf_counter() - t0
n1 = len(r1.states.t)

# ---- With steady state ----
gas2 = ct.Solution(scheme)
gas2.TPX = T, P, X
r2 = Homo_Reactor(gas2, reactor_type, epsilon=0.01,
                   concentration_threshold=1e-11, matrix_threshold=0.1, relax_idx=5)

print("=" * 60)
print("With steady state checking...")
print("=" * 60)
t0 = time.perf_counter()
states, reached = r2.reaction_progress(t_end=t_end, track_steady_state=True, debug=True)
elapsed2 = time.perf_counter() - t0
n2 = len(r2.states.t)

# ---- Summary ----
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Without SS:  {n1:>6} steps,  {elapsed1:>8.2f} s")
print(f"With SS:     {n2:>6} steps,  {elapsed2:>8.2f} s,  reached={reached}")
print(f"Overhead:    {elapsed2 - elapsed1:+.2f} s ({(elapsed2/elapsed1 - 1)*100:+.1f}%)")
