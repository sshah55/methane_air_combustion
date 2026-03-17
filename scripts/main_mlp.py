import cantera as ct
import sys
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')
from Homo_ODE_version4 import Homo_Reactor
from AdaptiveMLP_v1 import *
from Homo_ODE_version4_MLP import Homo_Reactor as MLP_reactor
from plot_concentration_from_csv import plot_concentration_from_csv
import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time
import winsound


def to_csv(gas, states, out_dir):

    data = {
        't [s]': states.t,
        'T [K]': states.T,
        'P [Pa]': states.P,
        'rho [kg/m^3]': states.density,

    }
    for species_name in gas.species_names:
        species_index = gas.species_index(species_name)
        # Mole concentration = mole fraction × total mole density
        data[f'{species_name} [kmol/m^3]'] = states.X[:, species_index] * states.density_mole

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(out_dir, "data.csv"), index=False)


def cantera_sim(gas, T, P, phi, t_end, dt_max=1e-8, verbose=False):
    gas.TP = T, P
    gas.set_equivalence_ratio(phi, 'CH4', 'O2:1, N2:3.76') # 1
    r = ct.IdealGasConstPressureReactor(gas, clone=False)

    sim = ct.ReactorNet([r])
    sim.verbose = verbose

    # limit advance when temperature difference is exceeded
    delta_T_max = 20.
    r.set_advance_limit('temperature', delta_T_max)

    states = ct.SolutionArray(gas, extra=['t'])

    if verbose:
        print('{:10s} {:10s} {:10s} {:14s}'.format(
            't [s]', 'T [K]', 'P [Pa]', 'u [J/kg]'))
        
    t0 = time.perf_counter()
    while sim.time < t_end:
        sim.advance(sim.time + dt_max)
        states.append(r.phase.state, t=sim.time)
        if verbose:
            print('{:10.3e} {:10.3f} {:10.3f} {:14.6f}'.format(
                sim.time, r.T, r.phase.P, r.phase.u))
            
            
    wall = time.perf_counter() - t0
    final_T = states.T[-1]
    ch4_idx = gas.species_index('CH4')
    final_CH4 = states.X[-1, ch4_idx]
            
    return wall, states, final_T, final_CH4



def run_v4_adaptive(gas, T, P_pa, phi, t_end, dt, out_dir):
    """Adaptive-chemistry VODE solver (version 4)."""
    gas.TPX = T, P_pa, f"CH4:{phi:.3f}, O2:2.000, N2:7.520"
    reactor = Homo_Reactor(gas, "const_P",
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

def run_mlp(gas, T, P_pa, phi, t_end, dt, wrapper, out_dir=None):
    gas.TPX = T, P_pa, f"CH4:{phi:.3f}, O2:2.000, N2:7.520"
    reactor = MLP_reactor(gas, "const_P",
                           epsilon=0.01, concentration_threshold=1e-11,
                           dt=dt, matrix_threshold=0.1, relax_idx=5)
    t0 = time.perf_counter()
    reactor.adaptive_reaction_progress_MLP(t_end=t_end, wrapper=wrapper,
                                           step_batch=1000,
                                           full_progress_steps=2,
                                           track_switch_off=True)
    wall = time.perf_counter() - t0

    if out_dir is not None:
        csv_path = out_dir / "data.csv"
        reactor.to_csv(str(csv_path))
        reactor.track_switch_off_to_csv(str(out_dir / "switch_off.csv"))
        reactor.track_switch_on_to_csv(str(out_dir / "switch_on.csv"))

    n_steps = len(reactor.states.t) - 1
    final_T = reactor.states.T[-1]
    ch4_idx = gas.species_index('CH4')
    final_CH4 = reactor.states.X[-1, ch4_idx]
    return wall, n_steps, final_T, final_CH4


def sweep(gas, T_list, P_list, phi_list, t_end, dt, out_dir, wrapper=None):
    for T in T_list:
        for P in P_list:
            P_pa = P * ct.one_atm
            for phi in phi_list:


                print(f"Running T={T}K, P={P_pa:.0f}Pa, φ={phi}")


                out_subdir = out_dir / f"T{T}_P{P_pa:.0f}Pa_phi{phi}"
                out_subdir.mkdir(parents=True, exist_ok=True)


                # wall, n_steps, final_T, final_CH4 = run_v4_adaptive(gas, T, P_pa, phi, t_end, dt, out_subdir, save_data=True) # RUNNING SIM
                wall, n_steps, final_T, final_CH4 = run_mlp(gas, T, P_pa, phi, t_end, dt, wrapper, out_dir=out_subdir) # RUNNING SIM
                

                print(f"  Wall time: {wall:.2f}s, Steps: {n_steps}, Final T: {final_T:.1f}K, Final CH4: {final_CH4:.3e}")

def sweep_condition(gas, T, P, phi, t_end, dt, wrapper=None):

    
    P_pa = P * ct.one_atm
    model_dir = os.path.join("results", "model data", f"T{T}_P{P_pa:.0f}Pa_phi{phi}")
    adaptive_dir = os.path.join("results", "verification", "adaptive_v4", f"T{T}_P{P_pa:.0f}Pa_phi{phi}")
    ct_dir = os.path.join("results", "verification", "ct", f"T{T}_P{P_pa:.0f}Pa_phi{phi}")

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(adaptive_dir, exist_ok=True)
    os.makedirs(ct_dir, exist_ok=True)





    
    print(f"Running T={T}K, P={P_pa:.0f}Pa, φ={phi}")


    print("Running CT simulation...")
    wall, states, final_T, final_CH4 = cantera_sim(gas, T, P_pa, phi, t_end, dt, verbose=False)
    to_csv(gas, states, ct_dir)
    print(f"  Wall time: {wall:.2f}s, Final T: {final_T:.1f}K, Final CH4: {final_CH4:.3e}")

    print("Running adaptive simulation...")
    wall, n_steps, final_T, final_CH4 = run_v4_adaptive(gas, T, P_pa, phi, t_end, dt, out_dir=Path(adaptive_dir))
    print(f"  Wall time: {wall:.2f}s, Steps: {n_steps}, Final T: {final_T:.1f}K, Final CH4: {final_CH4:.3e}")

    print("Running MLP simulation...")
    wall, n_steps, final_T, final_CH4 = run_mlp(gas, T, P_pa, phi, t_end, dt, wrapper, out_dir=Path(model_dir))
    print(f"  Wall time: {wall:.2f}s, Steps: {n_steps}, Final T: {final_T:.1f}K, Final CH4: {final_CH4:.3e}")



def post_process(T,P,phi):

    P = P * ct.one_atm
    model_data = pd.read_csv(Path(f'results/model data/T{T}_P{P:.0f}Pa_phi{phi}/data.csv'))
    adaptive_data = pd.read_csv(Path(f'results/verification/adaptive_v4/T{T}_P{P:.0f}Pa_phi{phi}/data.csv'))
    ct_data = pd.read_csv(Path(f'results/verification/ct/T{T}_P{P:.0f}Pa_phi{phi}/data.csv'))
    
    plt.figure(figsize=(10, 6))

    # MODEL
    plt.plot(model_data['t [s]'], model_data['CH4 [kmol/m^3]'], label='MLP CH4', linestyle='--', color='blue')
    plt.plot(model_data['t [s]'], model_data['O2 [kmol/m^3]'], label='MLP O2', linestyle='--', color='green')
    plt.plot(model_data['t [s]'], model_data['CO2 [kmol/m^3]'], label='MLP CO2', linestyle='--', color='red')
    plt.plot(model_data['t [s]'], model_data['H2O [kmol/m^3]'], label='MLP H2O', linestyle='--', color='orange')

    # ADAPTIVE
    plt.plot(adaptive_data['t [s]'], adaptive_data['CH4 [kmol/m^3]'], label='adaptive CH4', color='blue')
    plt.plot(adaptive_data['t [s]'], adaptive_data['O2 [kmol/m^3]'], label='adaptive O2',  color='green')
    plt.plot(adaptive_data['t [s]'], adaptive_data['CO2 [kmol/m^3]'], label='adaptive CO2',  color='red')
    plt.plot(adaptive_data['t [s]'], adaptive_data['H2O [kmol/m^3]'], label='adaptive H2O', color='orange')


    plt.plot(ct_data['t [s]'], ct_data['CH4 [kmol/m^3]'], label='ct CH4', linestyle=':', color='blue')
    plt.plot(ct_data['t [s]'], ct_data['O2 [kmol/m^3]'], label='ct O2', linestyle=':', color='green')
    plt.plot(ct_data['t [s]'], ct_data['CO2 [kmol/m^3]'], label='ct CO2', linestyle=':', color='red')
    plt.plot(ct_data['t [s]'], ct_data['H2O [kmol/m^3]'], label='ct H2O', linestyle=':', color='orange')

    plt.xlabel('Time (s)')
    plt.ylabel('Concentration (kmol/m^3)')
    plt.title(f'Concentration Profiles for T={T}K, P={P}Pa, φ={phi}')
    plt.legend()
    plt.show()


def test_single_condition():
    wrapper = AdaptiveMLPWrapper(
        weights_path='adaptive_mlp_weights_v1.pth',
        mean_path='X_mean.npy',
        std_path='X_std.npy',
        input_dim=98,
        output_dim=96)
    T = 1500
    P = 1
    phi = 0.9
    t_end = 4e-3
    dt = 1e-8 

    gas = ct.Solution("./mechanisms/FFCM2.yaml")
    sweep_condition(gas, T, P, phi, t_end, dt, wrapper=wrapper)
    post_process(T, P, phi)


if __name__ == "__main__":
    t0 = time.perf_counter()
    try:
        test_single_condition()
        winsound.Beep(1000, 1000)
    except Exception as e:
        winsound.Beep(1000, 1000)
        raise e
    
    wall = time.perf_counter() - t0
    print(f"Total execution time: {wall:.2f}s")