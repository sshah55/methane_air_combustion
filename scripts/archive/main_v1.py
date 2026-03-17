import cantera as ct
import sys
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')
from Homo_ODE_version4 import Homo_Reactor
from plot_concentration_from_csv import plot_concentration_from_csv
import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def run_homo_ode():

    dir_path = 'results/homo_ode'
    Path(f'{dir_path}').mkdir(exist_ok=True)
    Path(f'{dir_path}/plots').mkdir(exist_ok=True)
    Path(f'{dir_path}/csv').mkdir(exist_ok=True)


    scheme = "./mechanisms/FFCM2.yaml"
    gas = ct.Solution(scheme)
    T_list = [1600, 1700, 1800]
    P_list = np.array([1, 10,20]) * ct.one_atm
    phi_list = [0.7, 1, 1.3]
    
    reactor_type = 'const_P'
    t_end = 7e-4
    dt = 1e-8

    for T in T_list:
        for P in P_list:
            for phi in phi_list:
                X = f"CH4: {phi: .3f}, O2:{2: .3f}, N2:{2*3.76: .3f}"
                gas.TPX = T, P, X  # FFCM II

                # create object
                yn = "n"
                
                if not Path(f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv').exists():
                    reactor = Homo_Reactor(gas, reactor_type, epsilon=0.01, concentration_threshold=1e-11, matrix_threshold=0.1, relax_idx=5)
                    reactor.reaction_progress(t_end=t_end)
                    reactor.to_csv(f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv')
                    
                else:
                    # yn = input("Rerun sim? [y/n]")
                    if yn.lower() == 'y':
                        reactor.reaction_progress(t_end=t_end)
                        reactor.to_csv(f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv')
                
                # plotting
                df = pd.read_csv(f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv')

                plt.clf()
                plt.suptitle(f'FFCM2 Mechanism: {T}K, {P:.0f}atm, φ={phi}', y=0.995)
                plt.subplot(2, 1, 1)
                plt.plot(df['t [s]'], df['CH4 [kmol/m^3]'], label='CH4')
                plt.plot(df['t [s]'], df['O2 [kmol/m^3]'], label='O2')
                plt.plot(df['t [s]'], df['H2O [kmol/m^3]'], label='H2O')
                plt.plot(df['t [s]'], df['CO2 [kmol/m^3]'], label='CO2')
                plt.xlabel('Time (ms)')
                plt.ylabel('Concentration (kmol/m^3)')

                plt.subplot(2, 1, 2)
                plt.plot(df['t [s]'], df['H2 [kmol/m^3]'], label='H2')
                plt.plot(df['t [s]'], df['H [kmol/m^3]'], label='H')
                plt.plot(df['t [s]'], df['OH [kmol/m^3]'], label='OH')
                plt.plot(df['t [s]'], df['CO [kmol/m^3]'], label='CO')
                plt.xlabel('Time (ms)')
                plt.ylabel('Concentration (kmol/m^3)')
                # plt.title('Fuel and Oxidizer Consumption')
                plt.legend()
                plt.tight_layout()
                plt.savefig(f'{dir_path}/plots/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.png')
                # plt.show()

def to_csv(gas, states, filename):

    data = {
        't': states.t,
        'T': states.T,
        'P': states.P,
        'rho_kg_m3': states.density,
        'mole_density_kmol_m3': states.density_mole
    }
    for species_name in gas.species_names:
        species_index = gas.species_index(species_name)
        # Mole concentration = mole fraction × total mole density
        data[f'{species_name}'] = states.X[:, species_index] * states.density_mole

    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)


def cantera_sim(gas, T, P, phi, t_end, dt_max=1e-8):

    gas.TP = T, P
    gas.set_equivalence_ratio(phi, 'CH4', 'O2:1, N2:3.76') # 1
    r = ct.IdealGasConstPressureReactor(gas, clone=False)

    sim = ct.ReactorNet([r])
    sim.verbose = True

    # limit advance when temperature difference is exceeded
    delta_T_max = 20.
    r.set_advance_limit('temperature', delta_T_max)

    states = ct.SolutionArray(gas, extra=['t'])


    print('{:10s} {:10s} {:10s} {:14s}'.format(
        't [s]', 'T [K]', 'P [Pa]', 'u [J/kg]'))
    while sim.time < t_end:
        sim.advance(sim.time + dt_max)
        states.append(r.phase.state, t=sim.time*1e3)
        print('{:10.3e} {:10.3f} {:10.3f} {:14.6f}'.format(
            sim.time, r.T, r.phase.P, r.phase.u))
    return states

def run_cantera_sim():

    dir_path = 'results/ct'
    Path(f'{dir_path}/plots').mkdir(exist_ok=True)
    Path(f'{dir_path}/csv').mkdir(exist_ok=True)

    scheme = "./mechanisms/FFCM2.yaml"
    gas = ct.Solution(scheme)
    T_list = [1600, 2700, 1800]
    P_list = np.array([1, 10,20]) * ct.one_atm
    phi_list = [0.7, 1, 1.3]
    t_end = 7e-4
    dt = 1e-8

    for T in T_list:
        for P in P_list:
            for phi in phi_list:
                yn = 'n'
                if not Path(f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv').exists():
                    states = cantera_sim(gas, T, P, phi, t_end, dt_max=dt)
                    to_csv(gas, states, f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv')
                    
                else:
                    yn = input("Rerun sim? [y/n]")
                    if yn.lower() == 'y':
                        states = cantera_sim(gas, T, P, phi, t_end, dt_max=dt)
                        to_csv(gas, states, f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv')
                
                # plotting
                

                if yn.lower() == 'y':
                    pass
                else:
                    df = pd.read_csv(f'{dir_path}/csv/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.csv')
                    plt.clf()
                    plt.suptitle(f'FFCM2 Mechanism: {T}K, {P:.0f}atm, φ={phi}', y=0.995)
                    plt.subplot(2, 1, 1)
                    plt.plot(df['t'], df['CH4'], label='CH4')
                    plt.plot(df['t'], df['O2'], label='O2')
                    plt.plot(df['t'], df['H2O'], label='H2O')
                    plt.plot(df['t'], df['CO2'], label='CO2')
                    plt.xlabel('Time (ms)')
                    plt.ylabel('Concentration (kmol/m^3)')
                    plt.legend()

                    plt.subplot(2, 1, 2)
                    plt.plot(df['t'], df['H2'], label='H2')
                    plt.plot(df['t'], df['H'], label='H')
                    plt.plot(df['t'], df['OH'], label='OH')
                    plt.plot(df['t'], df['CO'], label='CO')
                    plt.xlabel('Time (ms)')
                    plt.ylabel('Concentration (kmol/m^3)')
                    # plt.title('Fuel and Oxidizer Consumption')
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(f'{dir_path}/plots/FFCM2_mechanism_{T}K_{P:.0f}atm_{phi}.png')
                    # plt.show()






def main():
    
    # run_cantera_sim()
    run_homo_ode()



if __name__ == "__main__":
    print(os.getcwd())  # Shows where you're actually running from
    main()
