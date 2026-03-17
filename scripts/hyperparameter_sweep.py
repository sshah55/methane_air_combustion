import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from multiprocessing import Pool
import itertools
import os
import winsound
import sys
sys.path.append('C:\\Users\\samayhs\\Documents\\CanteraResearch\\methane_air_combustion\\scripts\\helpers')
from AdaptiveMLP_v1 import AdaptiveMLP, AdaptiveMLPDataset, train_model, COLORS
from colorama import Fore, Style, init
init()

def val_loss_trend(val_loss_history, window=100):
    recent = np.array(val_loss_history[-window:])
    x = np.arange(len(recent))
    slope, _ = np.polyfit(x, recent, 1)
    return slope

def train_config(args):
    worker_id, lr, dropout, hidden_dim = args
    color = COLORS[worker_id % len(COLORS)]
    tag = f"lr{lr}_do{dropout}_hd{hidden_dim}"

    print(f"{color}Worker {worker_id} starting: {tag}{Style.RESET_ALL}")

    X_train_raw = np.load("model/X_train.npy")
    Y_train = np.load("model/Y_train.npy")

    X_mean = X_train_raw.mean(axis=0)
    X_std = X_train_raw.std(axis=0) + 1e-8
    X_train = (X_train_raw - X_mean) / X_std

    X_train_split, X_val, Y_train_split, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)

    loader     = DataLoader(AdaptiveMLPDataset(X_train_split, Y_train_split), batch_size=64, shuffle=True)
    val_loader = DataLoader(AdaptiveMLPDataset(X_val, Y_val), batch_size=64, shuffle=False)

    model     = AdaptiveMLP(X_train.shape[1], Y_train.shape[1], hidden_dim=hidden_dim, dropout_rate=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    _, val_loss_history = train_model(model, loader, val_loader, nn.BCELoss(), optimizer, epochs=1000, plot=False, verbose=True, verbose_interval=50, color=color)

    final_val_loss = val_loss_history[-1]
    tag = f"lr{lr}_do{dropout}_hd{hidden_dim}"
    save_dir = os.path.join("model", f"v1_{tag}")
    os.makedirs(save_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(save_dir, "weights.pth"))
    np.save(os.path.join(save_dir, "X_mean.npy"), X_mean)
    np.save(os.path.join(save_dir, "X_std.npy"), X_std)
    np.save(os.path.join(save_dir, "val_loss_history.npy"), np.array(val_loss_history))

    trend = val_loss_trend(val_loss_history)

    with open(os.path.join(save_dir, "config.txt"), "w") as f:
        f.write(f"lr: {lr}\n")
        f.write(f"dropout: {dropout}\n")
        f.write(f"hidden_dim: {hidden_dim}\n")
        f.write(f"final_val_loss: {final_val_loss:.6f}\n")
        f.write(f"val_loss_trend: {trend:.6f}\n")

    print(f"Done lr={lr}, dropout={dropout}, hd={hidden_dim} — val loss: {final_val_loss:.4f}")
    return tag, final_val_loss


if __name__ == "__main__":
    try:
        configs = list(itertools.product(
            [0.001, 0.0005, 0.0001],
            [0.2, 0.3, 0.4],
            [512, 1024],
        ))
        configs_with_ids = [(i, *c) for i, c in enumerate(configs)]

        with Pool(processes=8) as pool:
            results = pool.map(train_config, configs_with_ids)

        results.sort(key=lambda x: x[1])
        print("\nRanking:")
        for tag, val_loss in results:
            print(f"  {tag}: {val_loss:.4f}")
        print(f"\nBest: {results[0][0]} — val loss {results[0][1]:.4f}")
        winsound.Beep(1000, 1000)
    except Exception as e:
        winsound.Beep(1000, 1000)
        raise e