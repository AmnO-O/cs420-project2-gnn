"""PyTorch Geometric models (GCNConv, GATConv) and resumable validation tuning."""

import os
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv

from utils import SEEDS, mean_std, set_seed


class PyGGCN(nn.Module):
    def __init__(self, in_channels: int, hidden: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNConv(in_channels, hidden, cached=True)
        self.conv2 = GCNConv(hidden, out_channels, cached=True)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_hidden: bool = False):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.conv1(x, edge_index))
        x = F.dropout(h, p=self.dropout, training=self.training)
        out = self.conv2(x, edge_index)
        return (out, h) if return_hidden else out


class PyGGAT(nn.Module):
    def __init__(self, in_channels: int, hidden_per_head: int, out_channels: int, heads: int = 8, dropout: float = 0.6):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(in_channels, hidden_per_head, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_per_head * heads, out_channels, heads=1, concat=False, dropout=dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_hidden: bool = False):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.elu(self.conv1(x, edge_index))
        x = F.dropout(h, p=self.dropout, training=self.training)
        out = self.conv2(x, edge_index)
        return (out, h) if return_hidden else out


GCN_GRID = {
    "hidden": [16, 64],
    "dropout": [0.5, 0.7],
    "lr": [0.005, 0.01],
    "weight_decay": [5e-4, 5e-3],
}

GAT_GRID = {
    "hidden": [8, 16],  # per head (8 heads in layer 1)
    "dropout": [0.5, 0.7],
    "lr": [0.005, 0.01],
    "weight_decay": [5e-4, 5e-3],
}


def train_pyg_once(
    model_name: str,
    data,
    hidden: int = 16,
    dropout: float = 0.5,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 200,
    seed: int = 0,
    return_artifacts: bool = False,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = data.x.to(device)
    ei = data.edge_index.to(device)
    y = data.y.to(device)
    tr = data.train_mask.to(device)
    va = data.val_mask.to(device)
    te = data.test_mask.to(device)
    num_classes = int(y.max() + 1)

    if model_name.lower() == "gcn":
        model = PyGGCN(data.num_features, hidden, num_classes, dropout=dropout).to(device)
    elif model_name.lower() == "gat":
        model = PyGGAT(data.num_features, hidden, num_classes, heads=8, dropout=dropout).to(device)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    # Weight decay on first layer only (consistent with own GCN)
    optimizer = torch.optim.Adam([
        {"params": model.conv1.parameters(), "weight_decay": weight_decay},
        {"params": model.conv2.parameters(), "weight_decay": 0.0},
    ], lr=lr)

    best_val = -1.0
    best_test = 0.0
    best_epoch = 0
    best_state = None
    history = {"train_loss": [], "train_acc": [], "val_acc": []} if return_artifacts else None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, ei)
        loss = F.cross_entropy(logits[tr], y[tr])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_logits = model(x, ei)
            preds = eval_logits.argmax(dim=1)
            val_acc = float((preds[va] == y[va]).float().mean().item())
            if return_artifacts:
                train_acc = float((preds[tr] == y[tr]).float().mean().item())
                history["train_loss"].append(float(loss.item()))
                history["train_acc"].append(train_acc)
                history["val_acc"].append(val_acc)
            if val_acc > best_val:
                best_val = val_acc
                best_test = float((preds[te] == y[te]).float().mean().item())
                best_epoch = epoch
                if return_artifacts:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    out = {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_acc": best_val,
        "test_acc": best_test,
    }
    if return_artifacts:
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            logits, hidden_repr = model(x, ei, return_hidden=True)
        out["history"] = history
        out["predictions"] = logits.argmax(dim=1).cpu().numpy().astype(int)
        out["hidden"] = hidden_repr.cpu().numpy().astype(np.float32)
    return out


def tune_pyg(
    model_name: str,
    data,
    param_grid: dict | None = None,
    seeds=SEEDS,
    results_path: str | None = None,
    run_tuning: bool = False,
) -> tuple[pd.DataFrame, dict]:
    if param_grid is None:
        param_grid = GCN_GRID if model_name.lower() == "gcn" else GAT_GRID
    keys = list(param_grid.keys())
    combos = list(itertools.product(*(param_grid[k] for k in keys)))

    if not run_tuning and results_path and os.path.exists(results_path):
        df = pd.read_csv(results_path)
        if len(df) >= len(combos):
            best = df.iloc[0]
            return df, {
                "hidden": int(best["hidden"]),
                "dropout": float(best["dropout"]),
                "lr": float(best["lr"]),
                "weight_decay": float(best["weight_decay"]),
            }

    rows = []
    done = set()
    if results_path and os.path.exists(results_path) and not run_tuning:
        prev = pd.read_csv(results_path)
        rows = prev.to_dict("records")
        done = {tuple(r[k] for k in keys) for r in rows}

    if results_path:
        os.makedirs(os.path.dirname(results_path), exist_ok=True)

    for idx, vals in enumerate(combos, 1):
        if vals in done:
            continue
        cfg = dict(zip(keys, vals))
        res = [train_pyg_once(model_name, data, **cfg, seed=s) for s in seeds]
        vm, vs = mean_std([r["val_acc"] for r in res])
        tm, ts = mean_std([r["test_acc"] for r in res])
        row = {**cfg, "val_mean": vm, "val_std": vs, "test_mean": tm, "test_std": ts}
        rows.append(row)
        df = pd.DataFrame(rows).sort_values("val_mean", ascending=False).reset_index(drop=True)
        if results_path:
            df.to_csv(results_path, index=False)  # checkpoint after every config
        print(f"[{model_name.upper()} {idx}/{len(combos)}] {cfg} -> val={vm*100:.2f}±{vs*100:.2f}% test={tm*100:.2f}±{ts*100:.2f}%")

    df = pd.DataFrame(rows).sort_values("val_mean", ascending=False).reset_index(drop=True)

    best = df.iloc[0]
    best_cfg = {
        "hidden": int(best["hidden"]),
        "dropout": float(best["dropout"]),
        "lr": float(best["lr"]),
        "weight_decay": float(best["weight_decay"]),
    }
    return df, best_cfg


def check_two_point_gap(own_gcn_runs: list[dict], pyg_gcn_runs: list[dict]) -> float:
    own_mean, own_std = mean_std([r["test_acc"] for r in own_gcn_runs])
    pyg_mean, pyg_std = mean_std([r["test_acc"] for r in pyg_gcn_runs])
    gap_pp = (own_mean - pyg_mean) * 100
    print(f"Own GCN (base):  {own_mean*100:.2f} ± {own_std*100:.2f}%")
    print(f"GCNConv (base):  {pyg_mean*100:.2f} ± {pyg_std*100:.2f}%")
    print(f"Gap (Own - PyG): {gap_pp:+.2f} percentage points")
    if abs(gap_pp) > 2.0:
        print("WARNING: gap exceeds 2 percentage points — inspect dropout, init, bias, weight decay, preprocessing.")
    else:
        print("OK: implementations agree within 2 percentage points.")
    return gap_pp
