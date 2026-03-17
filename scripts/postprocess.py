import matplotlib.pyplot as plt
import os
import pandas as pd





def ss_plot(T, P, phi):
    P = P * 101325
    result_dir = os.path.join("results", "tests", "adaptive_v4_ss", f"T{T}_P{P}Pa_phi{phi}", "data.csv")

    df = pd.read_csv(result_dir)

    fig, ax = plt.subplots(2,1, figsize=(10, 6))

    ax[0].plot(df['t [s]'], df['T [K]'], label='Temperature (K)')
    ax[0].set_xlabel('Time (s)')
    ax[0].set_ylabel('Temperature (K)')
    ax[0].set_title(f'Temperature vs Time (T={T}K, P={P}Pa, φ={phi})')
    ax[0].legend()

    ax[1].plot(df['t [s]'], df['CH4 [kmol/m^3]'], label='CH4 Concentration (kmol/m^3)')
    ax[1].set_xlabel('Time (s)')
    ax[1].set_ylabel('CH4 Concentration (kmol/m^3)')
    ax[1].set_title(f'CH4 Concentration vs Time (T={T}K, P={P}Pa, φ={phi})')
    ax[1].legend() 



    plt.tight_layout()
    plt.show()

def adaptive_plot(T, P, phi):
    P = P * 101325
    result_dir = os.path.join("results", "training data", "adaptive_v4", f"T{T}_P{P}Pa_phi{phi}", "data.csv")

    df = pd.read_csv(result_dir)

    fig, ax = plt.subplots(2,1, figsize=(10, 6))

    ax[0].plot(df['t [s]'], df['T [K]'], label='Temperature (K)')
    ax[0].set_xlabel('Time (s)')
    ax[0].set_ylabel('Temperature (K)')
    ax[0].set_title(f'Temperature vs Time (T={T}K, P={P}Pa, φ={phi})')
    ax[0].legend()

    ax[1].plot(df['t [s]'], df['CH4 [kmol/m^3]'], label='CH4 Concentration (kmol/m^3)')
    ax[1].set_xlabel('Time (s)')
    ax[1].set_ylabel('CH4 Concentration (kmol/m^3)')
    ax[1].set_title(f'CH4 Concentration vs Time (T={T}K, P={P}Pa, φ={phi})')
    ax[1].legend() 



    plt.tight_layout()
    plt.show()


# if __name__ == "__main__":
#     T = 1800
#     P = 1
#     phi = 0.5
#     # ss_plot(T, P, phi)
#     adaptive_plot(T, P, phi)