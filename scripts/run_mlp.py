import numpy as np
import pandas as pd
import time
import cantera as ct
import sys
from sklearn.model_selection import train_test_split
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')
from Homo_ODE_version4 import Homo_Reactor
from AdaptiveMLP_v1 import *
from plot_concentration_from_csv import plot_concentration_from_csv
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn
import torch
import matplotlib.pyplot as plt


T_list = [1200, 1400, 1600, 1800]
P_list = [1]
phi_list = [0.7, 1.0, 1.3]

generate_training_data(T_list, P_list, phi_list)


X_train_raw = np.load("X_train.npy")
Y_train = np.load("Y_train.npy")

print(f"Fraction of 1s in labels: {Y_train.mean():.3f}")

X_mean = X_train_raw.mean(axis=0)
X_std = X_train_raw.std(axis=0) + 1e-8  # Add small value to avoid divide-by-zero

X_train = (X_train_raw - X_mean) / X_std


X_train_split, X_val, Y_train_split, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)


dataset1 = AdaptiveMLPDataset(X_train_split, Y_train_split)
dataset1_val = AdaptiveMLPDataset(X_val, Y_val)



loader = DataLoader(dataset1, batch_size=20, shuffle=True)
val_loader = DataLoader(dataset1_val, batch_size=20, shuffle=False)

input_dim = X_train.shape[1]
output_dim = Y_train.shape[1]

print(f"Input dim: {input_dim}, Output dim: {output_dim}")

width = 512
depth = 5
model = AdaptiveMLP(input_dim, output_dim)
loss = nn.BCELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


_,_ = train_model(model, loader, val_loader, loss, optimizer, epochs=1000, plot=True, verbose=True, verbose_interval=10)

torch.save(model.state_dict(), 'model/adaptive_mlp_weights_v1.pth')
np.save('model/X_mean.npy', X_mean)
np.save('model/X_std.npy', X_std)
print("Model and normalization params saved!")