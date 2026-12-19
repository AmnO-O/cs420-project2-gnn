"""From-scratch GCN implementation (NO torch_geometric.nn or GNN libraries)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import SEEDS, mean_std, set_seed


def build_norm_adj(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Build sparse coalesced A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}."""
    ei = edge_index.detach().cpu().long()
    u, v = ei[0], ei[1]
    # Remove any existing self-loops, make symmetric, deduplicate
    keep = u != v
    u, v = u[keep], v[keep]
    row = torch.cat([u, v])
    col = torch.cat([v, u])
    pairs = torch.stack([row, col], dim=0)
    pairs = torch.unique(pairs, dim=1)

    # Add exactly one self-loop per node
    self_loops = torch.arange(num_nodes, dtype=torch.long)
    self_loops = torch.stack([self_loops, self_loops], dim=0)
    idx = torch.cat([pairs, self_loops], dim=1)

    # Degree with self-loops is always >= 1 (even for isolated nodes)
    deg = torch.zeros(num_nodes, dtype=torch.float32)
    deg.scatter_add_(0, idx[0], torch.ones(idx.size(1), dtype=torch.float32))
    deg_inv_sqrt = deg.pow(-0.5)
    vals = deg_inv_sqrt[idx[0]] * deg_inv_sqrt[idx[1]]

    adj = torch.sparse_coo_tensor(idx, vals, (num_nodes, num_nodes), dtype=torch.float32)
    return adj.coalesce()


def sanity_check_adj() -> None:
    """Verify build_norm_adj on the 4-node graph: (0,1), (0,2), (1,2), (2,3)."""
    edge_index = torch.tensor([[0, 0, 1, 2], [1, 2, 2, 3]], dtype=torch.long)
    adj_dense = build_norm_adj(edge_index, num_nodes=4).to_dense()
    expected = torch.tensor([
        [1/3, 1/3, 1/np.sqrt(12), 0.0],
        [1/3, 1/3, 1/np.sqrt(12), 0.0],
        [1/np.sqrt(12), 1/np.sqrt(12), 1/4, 1/np.sqrt(8)],
        [0.0, 0.0, 1/np.sqrt(8), 1/2],
    ], dtype=torch.float32)

    print("Computed A_hat:\n", np.round(adj_dense.numpy(), 4))
    print("Expected A_hat:\n", np.round(expected.numpy(), 4))
    assert torch.allclose(adj_dense, expected, atol=1e-4), "A_hat sanity check failed!"
    print("Sanity check PASSED (torch.allclose, atol=1e-4).")


def memory_comparison(num_nodes: int = 19717, num_undirected_edges: int = 44324) -> None:
    dense_bytes = num_nodes * num_nodes * 4  # float32
    nnz = 2 * num_undirected_edges + num_nodes  # symmetric edges + self-loops
    sparse_bytes = nnz * (2 * 8 + 4)  # int64 row + int64 col + float32 value
    print(f"Dense float32: {num_nodes}^2 x 4 B = {dense_bytes:,} B (~{dense_bytes / 1e9:.2f} GB)")
    print(f"Sparse COO:    ({2 * num_undirected_edges:,} + {num_nodes:,}) x 20 B = {sparse_bytes:,} B (~{sparse_bytes / 1e6:.2f} MB)")
    print(f"Ratio:         {dense_bytes / sparse_bytes:.0f}x smaller")


class GCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(adj, x @ self.weight) + self.bias


class GCN(nn.Module):
    """L-layer GCN matching Kipf & Welling (2017): dropout on input of each layer, ReLU between layers only."""

    def __init__(self, in_features: int, hidden: int, out_features: int, num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        assert num_layers >= 1
        self.dropout = dropout
        self.layers = nn.ModuleList()
        if num_layers == 1:
            self.layers.append(GCNLayer(in_features, out_features))
        else:
            self.layers.append(GCNLayer(in_features, hidden))
            for _ in range(num_layers - 2):
                self.layers.append(GCNLayer(hidden, hidden))
            self.layers.append(GCNLayer(hidden, out_features))

    def forward(self, x: torch.Tensor, adj: torch.Tensor, return_hidden: bool = False):
        h = x
        first_hidden = None
        for i, layer in enumerate(self.layers):
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = layer(h, adj)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                if i == 0:
                    first_hidden = h
        if return_hidden:
            return h, (first_hidden if first_hidden is not None else h)
        return h


def train_gcn_once(
    data,
    adj: torch.Tensor | None = None,
    hidden: int = 16,
    dropout: float = 0.5,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 200,
    num_layers: int = 2,
    seed: int = 0,
    return_artifacts: bool = False,
    train_mask_override: torch.Tensor | None = None,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = data.x.to(device)
    y = data.y.to(device)
    tr = (train_mask_override if train_mask_override is not None else data.train_mask).to(device)
    va = data.val_mask.to(device)
    te = data.test_mask.to(device)
    if adj is None:
        adj = build_norm_adj(data.edge_index, data.num_nodes)
    adj = adj.to(device)

    model = GCN(data.num_features, hidden, int(y.max() + 1), num_layers=num_layers, dropout=dropout).to(device)

    # Weight decay on the first layer only (matches Kipf & Welling 2017 and PyG GCNConv setup)
    param_groups = [{"params": model.layers[0].parameters(), "weight_decay": weight_decay}]
    if len(model.layers) > 1:
        param_groups.append({"params": list(model.layers[1:].parameters()), "weight_decay": 0.0})
    optimizer = torch.optim.Adam(param_groups, lr=lr)

    best_val = -1.0
    best_test = 0.0
    best_epoch = 0
    best_state = None
    history = {"train_loss": [], "train_acc": [], "val_acc": []} if return_artifacts else None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, adj)
        loss = F.cross_entropy(logits[tr], y[tr])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_logits = model(x, adj)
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
            logits, hidden_repr = model(x, adj, return_hidden=True)
        out["history"] = history
        out["predictions"] = logits.argmax(dim=1).cpu().numpy().astype(int)
        out["hidden"] = hidden_repr.cpu().numpy().astype(np.float32)
        out["logits"] = logits.cpu().numpy().astype(np.float32)
    return out


def plot_training_curves(history: dict, name: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history["train_loss"], label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title(f"{name}: Own GCN Training Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train acc (eval mode)")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(f"{name}: Own GCN Accuracy Curves")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def experiment_depth(
    data,
    adj: torch.Tensor | None = None,
    layers=(1, 2, 4, 8, 16),
    seeds=SEEDS,
    n_pairs: int = 10000,
    pair_seed: int = 42,
) -> pd.DataFrame:
    """Experiment 1: test accuracy and mean cosine similarity of logits vs depth L."""
    if adj is None:
        adj = build_norm_adj(data.edge_index, data.num_nodes)

    rng = np.random.default_rng(pair_seed)
    n = data.num_nodes
    i_idx = rng.integers(0, n, size=n_pairs)
    j_idx = (i_idx + rng.integers(1, n, size=n_pairs)) % n  # guarantees i != j

    rows = []
    for L in layers:
        accs, cos_sims = [], []
        for s in seeds:
            res = train_gcn_once(data, adj=adj, num_layers=L, seed=s, return_artifacts=True)
            accs.append(res["test_acc"])
            z = torch.from_numpy(res["logits"])
            sim = F.cosine_similarity(z[i_idx], z[j_idx], dim=1, eps=1e-8).mean().item()
            cos_sims.append(sim)
        am, a_std = mean_std(accs)
        cm, c_std = mean_std(cos_sims)
        rows.append({
            "L": L,
            "test_mean": am,
            "test_std": a_std,
            "cosine_mean": cm,
            "cosine_std": c_std,
        })
    return pd.DataFrame(rows)


def plot_depth_experiment(df: pd.DataFrame, name: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.errorbar(df["L"], df["test_mean"] * 100, yerr=df["test_std"] * 100, marker="o", capsize=4)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(df["L"])
    ax1.set_xticklabels([str(x) for x in df["L"]])
    ax1.set_xlabel("Number of layers (L)")
    ax1.set_ylabel("Test accuracy (%)")
    ax1.set_title(f"{name}: Test Accuracy vs Depth")
    ax1.grid(alpha=0.3)

    ax2.errorbar(df["L"], df["cosine_mean"], yerr=df["cosine_std"], marker="s", color="tab:orange", capsize=4)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(df["L"])
    ax2.set_xticklabels([str(x) for x in df["L"]])
    ax2.set_xlabel("Number of layers (L)")
    ax2.set_ylabel("Avg cosine similarity (logits)")
    ax2.set_title(f"{name}: Over-smoothing vs Depth")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
