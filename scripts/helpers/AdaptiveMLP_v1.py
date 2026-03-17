import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import cantera as ct
import numpy as np
import pandas as pd
import winsound
import os
from colorama import Fore, Style, init
init()

COLORS = [
    Fore.RED, Fore.GREEN, Fore.YELLOW, Fore.BLUE,
    Fore.MAGENTA, Fore.CYAN, Fore.WHITE, Fore.LIGHTRED_EX,
    Fore.LIGHTGREEN_EX, Fore.LIGHTYELLOW_EX, Fore.LIGHTBLUE_EX,
    Fore.LIGHTMAGENTA_EX, Fore.LIGHTCYAN_EX
]

class AdaptiveMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=512,dropout_rate=0.2):
        super(AdaptiveMLP, self).__init__()
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim//2)
        self.fc2 = nn.Linear(hidden_dim//2, hidden_dim//4)
        self.fc_out = nn.Linear(hidden_dim//4, output_dim)
        self.dropout = nn.Dropout(dropout_rate)  
        self.relu = nn.ReLU()
        

    def forward(self, x):
        out = self.fc_in(x)
        out = self.relu(out)
        out = self.dropout(out)  
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)  
        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout(out)  
        out = self.fc_out(out)
        return torch.sigmoid(out)
    

class AdaptiveMLPDataset(torch.utils.data.Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
    

class AdaptiveMLPWrapper:
    def __init__(self, weights_path, mean_path, std_path, input_dim, output_dim,hidden_dim=512,dropout_rate=0.2, version='v1'):

        ## INITIALIZE PATHS
        weights_path = os.path.join("model", version, weights_path)
        mean_path = os.path.join("model", version, mean_path)
        std_path = os.path.join("model", version, std_path)


        # LOAD MODEL AND NORMALIZATION PARAMETERS
        self.model = AdaptiveMLP(input_dim, output_dim, hidden_dim, dropout_rate)
        self.model.load_state_dict(torch.load(weights_path))
        self.model.eval()
        self.mean = np.load(mean_path)
        self.std = np.load(std_path)

    def predict(self, X_raw):
        X_norm = (X_raw - self.mean) / self.std
        X_tensor = torch.tensor(X_norm, dtype=torch.float32)
        with torch.no_grad():
            output = self.model(X_tensor)
        return (output.numpy() > 0.5).astype(int)  # Returns binary array


# =================== Training Functions ===================


def train_model(model, loader, validation_loader, loss_fn, optimizer, epochs=1000, plot=False, verbose=True, verbose_interval=10, color=''):
    loss_history = []
    val_loss_history = []
    for i in range(epochs):
        model.train()
        train_loss = 0
        for batchx, batchy in loader:

            
            optimizer.zero_grad()
            prediction = model(batchx)

            loss_val = loss_fn(prediction, batchy)

            loss_val.backward()
            optimizer.step()
            train_loss += loss_val.item()
        
        model.eval()
        loss_history.append(train_loss / len(loader))
        with torch.no_grad():
            val_loss_total = 0
            for valx, valy in validation_loader:
                val_prediction = model(valx)
                val_loss = loss_fn(val_prediction, valy)
                val_loss_total += val_loss.item()
            val_loss_history.append(val_loss_total / len(validation_loader))

        if verbose and (i % verbose_interval == 0 or i == epochs - 1):
            print(f"{color}Epoch {i}, Loss: {train_loss / len(loader)}, Val Loss: {val_loss_total / len(validation_loader)}{Style.RESET_ALL}")
            

    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))


        ax[0].plot(loss_history, label='Train Loss')
        ax[0].set_title('Training Loss')
        ax[0].set_xlabel('Epoch')
        ax[0].set_ylabel('Loss')

        ax[1].plot(val_loss_history, label='Validation Loss', color='orange')
        ax[1].set_title('Validation Loss')
        ax[1].set_xlabel('Epoch')
        ax[1].set_ylabel('Loss')
        ax[1].legend()

        gap = [abs(t - v) for t, v in zip(loss_history, val_loss_history)]
        ax[2].plot(gap, label='Loss Gap', color='green')
        ax[2].set_title('Loss Gap')
        ax[2].set_xlabel('Epoch')
        ax[2].set_ylabel('Loss Gap')
        ax[2].legend()

        plt.tight_layout()
        winsound.Beep(1000, 500)
        plt.show()
    
    return loss_history, val_loss_history

def generate_training_data(T_list, P_list, phi_list, run_adaptive_sim = False):
    X_train = []
    Y_train = []

    for T_init in T_list:
        for pressure in P_list:
            P_pa = pressure * ct.one_atm
            for phi in phi_list:
                print(f"Processing T={T_init}K, P={P_pa:.0f}Pa, φ={phi}")

                try:
                    data = pd.read_csv(f"results/training data/adaptive_v4_ss/T{T_init}_P{P_pa:.0f}Pa_phi{phi}/data.csv")
                    switch_off_df = pd.read_csv(f"results/training data/adaptive_v4_ss/T{T_init}_P{P_pa:.0f}Pa_phi{phi}/switch_off.csv")
                
                


                    headers = data.columns.tolist()
                    headers = headers[4:]

                    initial_row = data[data['t [s]'] == 0.0].iloc[0]
                    concentrations = initial_row[headers].values

                    T = initial_row['T [K]']
                    P = initial_row['P [Pa]']
                    X_initial = np.concatenate([[P,T],concentrations])
                    X_train.append(X_initial)
                    Y_train.append([0] *  len(headers))


                    for idx, row in switch_off_df.iterrows():
                        species_dict = {header[:-11]: 0 for header in headers}
                        t = row["t_start"]
                        xdata = data[data['t [s]'] == t].iloc[0].values.tolist()
                        T = xdata[2]
                        P = xdata[1]
                        xdata = xdata[4:]
                        X_train.append(np.concatenate([[P, T],xdata]))
                        ydata = row[3:].values.tolist()
                        for species in ydata:
                            if pd.isna(species):
                                break
                            species_dict[species] = 1
                        Y_train.append(list(species_dict.values()))
                except Exception as e:
                    print(f"Error processing T={T_init}K, P={P_pa:.0f}Pa, φ={phi}: {e}")
                    continue

    Y_train = np.array(Y_train)
    X_train = np.array(X_train)

    np.save("model/v1/X_train.npy", X_train)
    np.save("model/v1/Y_train.npy", Y_train)

    # X_train as CSV
    X_df = pd.DataFrame(X_train, columns=['P [Pa]', 'T [K]'] + headers)
    X_df.to_csv('model/v1/X_train.csv', index=False)

    # Y_train as CSV
    Y_df = pd.DataFrame(Y_train, columns=headers)
    Y_df.to_csv('model/v1/Y_train.csv', index=False)

