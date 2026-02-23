"""Plot v5 verification result to visually check for steady state."""

import pandas as pd
import matplotlib.pyplot as plt

csv_path = 'results/verification/v5_1600K_101325Pa_phi1.3.csv'
df = pd.read_csv(csv_path)

fig, axes = plt.subplots(3, 1, figsize=(10, 10))

# Temperature
axes[0].plot(df['t [s]'], df['T [K]'])
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Temperature (K)')
axes[0].set_title('Temperature vs Time')

# Major species
axes[1].plot(df['t [s]'], df['CH4 [kmol/m^3]'], label='CH4')
axes[1].plot(df['t [s]'], df['O2 [kmol/m^3]'], label='O2')
axes[1].plot(df['t [s]'], df['H2O [kmol/m^3]'], label='H2O')
axes[1].plot(df['t [s]'], df['CO2 [kmol/m^3]'], label='CO2')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Concentration (kmol/m^3)')
axes[1].set_title('Major Species')
axes[1].legend()

# Radicals
axes[2].plot(df['t [s]'], df['H2 [kmol/m^3]'], label='H2')
axes[2].plot(df['t [s]'], df['H [kmol/m^3]'], label='H')
axes[2].plot(df['t [s]'], df['OH [kmol/m^3]'], label='OH')
axes[2].plot(df['t [s]'], df['CO [kmol/m^3]'], label='CO')
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Concentration (kmol/m^3)')
axes[2].set_title('Radicals')
axes[2].legend()

plt.suptitle('V5: 1600K, 1atm, phi=1.3', y=1.0)
plt.tight_layout()
plt.savefig('results/verification/v5_1600K_101325Pa_phi1.3.png', dpi=150)
plt.show()
