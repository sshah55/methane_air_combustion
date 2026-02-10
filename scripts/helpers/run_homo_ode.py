from Homo_ODE_version4 import *
import cantera as ct

scheme = "FFCM2.yaml"
# scheme = 'FFCM1_21.yaml'
# scheme = 'FFCM2_26.yaml'
gas = ct.Solution(scheme)
T = 1700
P = 1 * ct.one_atm
phi = 1
X = f"CH4: {phi: .3f}, O2:{2: .3f}, N2:{2*3.76: .3f}"
reactor_type = 'const_P'
t_end = 7e-4
dt = 1e-8
gas.TPX = T, P, X  # FFCM II

# create object
reactor = Homo_Reactor(gas, reactor_type, epsilon=0.01, 
                       concentration_threshold=1e-11, matrix_threshold=0.1, relax_idx=5)
reactor.reaction_progress(t_end=t_end)
reactor.to_csv('results/26_species_concentration.csv')
