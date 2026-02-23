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


def run_v4_adaptive(gas, T, P_pa, phi, t_end, dt, out_dir, save_data=False):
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

    if save_data:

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


def post_process(adaptive=None, model=None):

    model_data = pd.read_csv(Path('results/model data/adaptive_v4/T1600_P101325Pa_phi1.0/data.csv'))
    adaptive_data = pd.read_csv(Path('results/training data/adaptive_v4/T1600_P101325Pa_phi1.0/data.csv'))
    
    plt.figure(figsize=(10, 6))

    # MODEL
    plt.plot(model_data['t [s]'], model_data['CH4 [kmol/m^3]'], label='MLP CH4', linestyle='--')
    plt.plot(model_data['t [s]'], model_data['O2 [kmol/m^3]'], label='MLP O2', linestyle='--')
    plt.plot(model_data['t [s]'], model_data['CO2 [kmol/m^3]'], label='MLP CO2', linestyle='--')
    plt.plot(model_data['t [s]'], model_data['H2O [kmol/m^3]'], label='MLP H2O', linestyle='--')


    plt.plot(model_data['t [s]'], model_data['CH4 [kmol/m^3]'], label='CH4')
    plt.plot(model_data['t [s]'], model_data['O2 [kmol/m^3]'], label='O2')
    plt.plot(model_data['t [s]'], model_data['CO2 [kmol/m^3]'], label='CO2')
    plt.plot(model_data['t [s]'], model_data['H2O [kmol/m^3]'], label='H2O')
    plt.xlabel('Time (s)')
    plt.ylabel('Temperature (K)')
    plt.legend()
    plt.show()


def main():
    wrapper = AdaptiveMLPWrapper(
        weights_path='model/adaptive_mlp_weights_v1.pth',
        mean_path='model/X_mean.npy',
        std_path='model/X_std.npy',
        input_dim=98,
        output_dim=96)
    T = [1500]
    P = [1]
    phi = [0.9]
    t_end = 12e-4
    dt = 1e-8 

    out_dir = Path("results") / "model data/adaptive_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    gas = ct.Solution("./mechanisms/FFCM2.yaml")
    sweep(gas, T, P, phi, t_end, dt, out_dir, wrapper=wrapper)
    post_process()


if __name__ == "__main__":
    main()