import pandas as pd
import matplotlib.pyplot as plt

def plot_concentration_from_csv(filepath, species_list, time_label='time', concentration_suffix= '', save_fig=False, fig_name='concentration_plot.png'):
    # Read the CSV file into a DataFrame
    df = pd.read_csv(filepath)
    
    # Plot the concentration of each species over time
    plt.figure(2, 1, figsize=(10, 6))
    for species in species_list:
        if species in df.columns:
            plt.plot(df[time_label], df[f"{species} {concentration_suffix}"], label=species)
        else:
            print(f"Warning: {species} not found in the CSV columns.")
    
    plt.xlabel('Time (s)')
    plt.ylabel('Concentration (mol/m^3)')
    plt.title('Species Concentration Over Time')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    if save_fig:
        plt.savefig(fig_name)
    plt.show()