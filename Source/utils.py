"""Shared utilities, graph exploration, MLP baseline, and Experiment 2."""

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import torch
from sklearn.neural_network import MLPClassifier
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_std(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.nan, np.nan
    if arr.size == 1:
        return float(arr[0]), np.nan
    return float(arr.mean()), float(arr.std(ddof=1))


def fmt_pct(mean: float, std: float) -> str:
    if np.isnan(mean):
        return "—"
    if np.isnan(std):
        return f"{mean * 100:.2f}%"
    return f"{mean * 100:.2f} ± {std * 100:.2f}%"


def load_dataset(name: str, root: str = "data"):
    dataset = Planetoid(root=root, name=name, transform=NormalizeFeatures())
    data = dataset[0]
    assert not torch.isnan(data.x).any(), f"NaN detected in {name} features"
    return dataset, data


def undirected_edges(edge_index: torch.Tensor) -> np.ndarray:
    """Return unique undirected edges (u, v) with u < v (no self-loops)."""
    ei = edge_index.detach().cpu().numpy()
    u, v = ei[0], ei[1]
    keep = u != v
    u, v = u[keep], v[keep]
    pairs = np.stack([np.minimum(u, v), np.maximum(u, v)], axis=1)
    return np.unique(pairs, axis=0)


def graph_stats(data) -> dict:
    n = data.num_nodes
    edges = undirected_edges(data.edge_index)
    m = len(edges)
    y = data.y.detach().cpu().numpy()
    num_classes = int(y.max() + 1)

    G = nx.Graph()
    G.add_nodes_from(range(n))  # add all nodes first so isolated nodes are kept
    G.add_edges_from(edges.tolist())

    components = list(nx.connected_components(G))
    largest_cc = max(len(c) for c in components)
    isolated = sum(1 for _, d in G.degree() if d == 0)

    same_label = (y[edges[:, 0]] == y[edges[:, 1]]).sum()
    homophily = float(same_label / m) if m > 0 else 0.0
    class_probs = np.bincount(y, minlength=num_classes) / n
    random_h = float((class_probs ** 2).sum())

    zero_feat_rows = int((data.x.abs().sum(dim=1) == 0).sum().item())

    return {
        "nodes": n,
        "undirected_edges": m,
        "features": data.num_features,
        "classes": num_classes,
        "avg_degree": 2 * m / n,
        "components": len(components),
        "largest_component": largest_cc,
        "isolated_nodes": isolated,
        "homophily": homophily,
        "random_homophily": random_h,
        "zero_feature_rows": zero_feat_rows,
        "train_nodes": int(data.train_mask.sum()),
        "val_nodes": int(data.val_mask.sum()),
        "test_nodes": int(data.test_mask.sum()),
        "label_rate": float(data.train_mask.sum()) / n,
    }


def plot_class_distributions(data, name: str) -> None:
    y = data.y.detach().cpu().numpy()
    num_classes = int(y.max() + 1)
    splits = {
        "Whole graph": np.ones(len(y), dtype=bool),
        "Train": data.train_mask.detach().cpu().numpy(),
        "Validation": data.val_mask.detach().cpu().numpy(),
        "Test": data.test_mask.detach().cpu().numpy(),
    }
    x = np.arange(num_classes)
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (label, mask) in enumerate(splits.items()):
        counts = np.bincount(y[mask], minlength=num_classes)
        pct = counts / counts.sum() * 100
        ax.bar(x + (i - 1.5) * width, pct, width, label=f"{label} (n={mask.sum()})")
    ax.set_xticks(x)
    ax.set_xlabel("Class")
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"{name}: Class Distribution by Split")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=9)  # below the axes, never over bars
    plt.tight_layout()
    plt.show()


def plot_degree_distribution(data, name: str) -> None:
    edges = undirected_edges(data.edge_index)
    deg = np.zeros(data.num_nodes, dtype=int)
    np.add.at(deg, edges[:, 0], 1)
    np.add.at(deg, edges[:, 1], 1)
    vals, counts = np.unique(deg, return_counts=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(vals, counts, width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Count (log scale)")
    ax.set_title(f"{name}: Degree Distribution (max={deg.max()}, mean={deg.mean():.2f})")
    plt.tight_layout()
    plt.show()


def degree_summary(data) -> pd.DataFrame:
    """Numbers behind the degree-distribution comment (undirected degrees, no self-loops)."""
    deg = np.bincount(undirected_edges(data.edge_index).ravel(), minlength=data.num_nodes)
    top = np.sort(deg)[::-1][: int(np.ceil(0.01 * len(deg)))]
    return pd.DataFrame([{
        "median": float(np.median(deg)),
        "mean": round(float(deg.mean()), 2),
        "max": int(deg.max()),
        "degree <= 2 (%)": round(float((deg <= 2).mean() * 100), 1),
        "degree <= 5 (%)": round(float((deg <= 5).mean() * 100), 1),
        "degree >= 20 (nodes)": int((deg >= 20).sum()),
        "edge ends held by top 1% nodes (%)": round(float(top.sum() / deg.sum() * 100), 1),
    }])


def class_homophily(data) -> pd.DataFrame:
    """Per class c: share of the neighbors of class-c nodes that also have label c."""
    y = data.y.detach().cpu().numpy()
    edges = undirected_edges(data.edge_index)
    src = np.concatenate([edges[:, 0], edges[:, 1]])  # each edge seen from both ends
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    classes = np.unique(y)
    return pd.DataFrame({
        "Class": classes,
        "Nodes": [int((y == c).sum()) for c in classes],
        "Same-label neighbors (%)": [round(float((y[dst[y[src] == c]] == c).mean() * 100), 1) for c in classes],
    })


def plot_2hop_subgraph(data, name: str, seed: int = 42) -> int:
    """Plot a 2-hop ego graph of a non-isolated node; returns chosen center node."""
    edges = undirected_edges(data.edge_index)
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    G.add_edges_from(edges.tolist())
    y = data.y.detach().cpu().numpy()

    rng = np.random.default_rng(seed)
    candidates = [n for n, d in G.degree() if 2 <= d <= 10]
    center = int(rng.choice(candidates))
    sub = nx.ego_graph(G, center, radius=2)
    # Cap visualization size so dense hubs stay readable
    if len(sub) > 80:
        nodes = [center] + list(G.neighbors(center))
        for nb in list(G.neighbors(center)):
            for n2 in G.neighbors(nb):
                if n2 not in nodes:
                    nodes.append(n2)
                if len(nodes) >= 80:
                    break
            if len(nodes) >= 80:
                break
        sub = G.subgraph(nodes)

    pos = nx.spring_layout(sub, seed=seed)
    cmap = plt.cm.tab10
    node_colors = [cmap(int(y[n]) % 10) for n in sub.nodes()]

    fig, ax = plt.subplots(figsize=(7, 6))
    nx.draw_networkx_edges(sub, pos, alpha=0.35, width=0.8, ax=ax)
    nx.draw_networkx_nodes(sub, pos, node_color=node_colors, node_size=90, ax=ax)
    nx.draw_networkx_nodes(sub, pos, nodelist=[center], node_color=[cmap(int(y[center]) % 10)],
                           node_size=220, edgecolors="black", linewidths=2, ax=ax)
    present = sorted({int(y[n]) for n in sub.nodes()})
    for c in present:
        ax.scatter([], [], color=cmap(c % 10), label=f"Class {c}")
    ax.set_title(f"{name}: 2-Hop Subgraph around Node {center} (n={len(sub)}, seed={seed})")
    ax.legend(title="Label", loc="best")
    ax.axis("off")
    plt.tight_layout()
    plt.show()
    return center


def train_mlp_once(
    X: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    hidden: int,
    alpha: float,
    seed: int,
    max_iter: int = 1000,
    return_artifacts: bool = False,
) -> dict:
    # early_stopping=False keeps the full train_mask intact; no validation leakage.
    clf = MLPClassifier(
        hidden_layer_sizes=(hidden,),
        alpha=alpha,
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        early_stopping=False,
        random_state=seed,
    )
    clf.fit(X[train_mask], y[train_mask])
    val_acc = float((clf.predict(X[val_mask]) == y[val_mask]).mean())
    preds = clf.predict(X)
    test_acc = float((preds[test_mask] == y[test_mask]).mean())

    out = {
        "seed": seed,
        "best_epoch": int(clf.n_iter_),
        "val_acc": val_acc,
        "test_acc": test_acc,
    }
    if return_artifacts:
        hidden_repr = np.maximum(0.0, X @ clf.coefs_[0] + clf.intercepts_[0])
        out["history"] = {"train_loss": list(clf.loss_curve_)}
        out["predictions"] = preds.astype(int)
        out["hidden"] = hidden_repr.astype(np.float32)
    return out


def tune_mlp(
    data,
    hidden_grid=(16, 64, 128, 256),
    alpha_grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    seeds=SEEDS,
    results_path: str | None = None,
    run_tuning: bool = False,
) -> tuple[pd.DataFrame, dict]:
    if not run_tuning and results_path and os.path.exists(results_path):
        df = pd.read_csv(results_path)
    else:
        X = data.x.detach().cpu().numpy()
        y = data.y.detach().cpu().numpy()
        tr = data.train_mask.detach().cpu().numpy()
        va = data.val_mask.detach().cpu().numpy()
        te = data.test_mask.detach().cpu().numpy()

        rows = []
        for h in hidden_grid:
            for a in alpha_grid:
                res = [train_mlp_once(X, y, tr, va, te, h, a, s) for s in seeds]
                vm, vs = mean_std([r["val_acc"] for r in res])
                tm, ts = mean_std([r["test_acc"] for r in res])
                rows.append({
                    "hidden": h,
                    "alpha": a,
                    "val_mean": vm,
                    "val_std": vs,
                    "test_mean": tm,
                    "test_std": ts,
                })
        df = pd.DataFrame(rows).sort_values("val_mean", ascending=False).reset_index(drop=True)
        if results_path:
            os.makedirs(os.path.dirname(results_path), exist_ok=True)
            df.to_csv(results_path, index=False)

    best = df.iloc[0]
    best_cfg = {"hidden": int(best["hidden"]), "alpha": float(best["alpha"])}
    return df, best_cfg


def experiment_fewer_labels(
    data,
    gcn_fn,
    mlp_cfg: dict,
    k_list=(1, 2, 5, 10, 20),
    seeds=SEEDS,
) -> pd.DataFrame:
    """Compare MLP vs own GCN when sampling k labeled nodes/class outside val & test."""
    X = data.x.detach().cpu().numpy()
    y = data.y.detach().cpu().numpy()
    val_mask = data.val_mask.detach().cpu().numpy()
    test_mask = data.test_mask.detach().cpu().numpy()
    pool_mask = ~(val_mask | test_mask)
    num_classes = int(y.max() + 1)

    rows = []
    for k in k_list:
        mlp_accs, gcn_accs = [], []
        for s in seeds:
            rng = np.random.default_rng(s)
            chosen = []
            for c in range(num_classes):
                candidates = np.where(pool_mask & (y == c))[0]
                chosen.extend(rng.choice(candidates, size=k, replace=False).tolist())
            new_train = np.zeros(len(y), dtype=bool)
            new_train[chosen] = True

            m_res = train_mlp_once(
                X, y, new_train, val_mask, test_mask,
                hidden=mlp_cfg["hidden"], alpha=mlp_cfg["alpha"], seed=s,
            )
            g_res = gcn_fn(data, seed=s, train_mask_override=torch.tensor(new_train))
            mlp_accs.append(m_res["test_acc"])
            gcn_accs.append(g_res["test_acc"])

        mm, ms = mean_std(mlp_accs)
        gm, gs = mean_std(gcn_accs)
        rows.append({
            "k": k,
            "mlp_mean": mm,
            "mlp_std": ms,
            "gcn_mean": gm,
            "gcn_std": gs,
            "gap_gcn_minus_mlp": gm - mm,
        })
    return pd.DataFrame(rows)


def plot_fewer_labels(df: pd.DataFrame, name: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(df["k"], df["mlp_mean"] * 100, yerr=df["mlp_std"] * 100,
                marker="o", capsize=4, label="MLP (tuned)")
    ax.errorbar(df["k"], df["gcn_mean"] * 100, yerr=df["gcn_std"] * 100,
                marker="s", capsize=4, label="Own GCN (base)")
    ax.set_xticks(df["k"])
    ax.set_xlabel("Labeled nodes per class (k)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"{name}: Experiment 2 — Fewer Labels")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
