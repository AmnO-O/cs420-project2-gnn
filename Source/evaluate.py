"""Evaluation, classification reports, confusion matrices, t-SNE, node & cross-dataset analysis."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from utils import fmt_pct, mean_std, undirected_edges


def summary_table(entries: list[dict]) -> pd.DataFrame:
    """Build the final test-accuracy comparison table from list of {model, config, runs}."""
    rows = []
    for e in entries:
        tm, ts = mean_std([r["test_acc"] for r in e["runs"]])
        vm, vs = mean_std([r["val_acc"] for r in e["runs"]])
        rows.append({
            "Model": e["model"],
            "Configuration": e["config"],
            "Val acc (%)": fmt_pct(vm, vs),
            "Test acc (%)": fmt_pct(tm, ts),
            "test_mean": tm,
            "test_std": ts,
        })
    return pd.DataFrame(rows)


def report_and_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, test_mask: np.ndarray, title: str) -> dict:
    yt = y_true[test_mask]
    yp = y_pred[test_mask]
    print(f"\n=== Classification Report: {title} ===")
    print(classification_report(yt, yp, digits=4))
    cm = confusion_matrix(yt, yp)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {title}")
    plt.tight_layout()
    plt.show()

    return {"report": classification_report(yt, yp, output_dict=True), "cm": cm}


def plot_tsne_comparison(gcn_hidden: np.ndarray, mlp_hidden: np.ndarray, y: np.ndarray, name: str, seed: int = 0) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    cmap = plt.cm.tab10
    num_classes = int(y.max() + 1)

    for ax, emb, label in [
        (ax1, gcn_hidden, "Own GCN (1st layer output)"),
        (ax2, mlp_hidden, "MLP (hidden layer output)"),
    ]:
        tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca", learning_rate="auto")
        z2 = tsne.fit_transform(emb)
        for c in range(num_classes):
            mask = y == c
            ax.scatter(z2[mask, 0], z2[mask, 1], s=10, alpha=0.7, color=cmap(c % 10), label=f"Class {c}")
        ax.set_title(f"{name}: t-SNE — {label}")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(markerscale=2, fontsize=8, loc="best")
    plt.tight_layout()
    plt.show()


def class_f1_diff(y_true: np.ndarray, mlp_pred: np.ndarray, gcn_pred: np.ndarray, test_mask: np.ndarray) -> pd.DataFrame:
    yt = y_true[test_mask]
    classes = np.unique(yt)
    f1_mlp = f1_score(yt, mlp_pred[test_mask], labels=classes, average=None, zero_division=0)
    f1_gcn = f1_score(yt, gcn_pred[test_mask], labels=classes, average=None, zero_division=0)
    return pd.DataFrame({
        "Class": classes,
        "MLP F1": np.round(f1_mlp, 4),
        "GCN F1": np.round(f1_gcn, 4),
        "GCN - MLP": np.round(f1_gcn - f1_mlp, 4),
    })


def node_level_analysis(data, mlp_preds_list: list[np.ndarray], gcn_preds_list: list[np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean ± std test accuracy across seeds grouped by degree and neighbor-label share."""
    n = data.num_nodes
    y = data.y.detach().cpu().numpy()
    te = data.test_mask.detach().cpu().numpy()
    edges = undirected_edges(data.edge_index)

    deg = np.zeros(n, dtype=int)
    same = np.zeros(n, dtype=int)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
        if y[u] == y[v]:
            same[u] += 1
            same[v] += 1

    deg_bins = [
        ("0 (isolated)", te & (deg == 0)),
        ("1–2", te & (deg >= 1) & (deg <= 2)),
        ("3–5", te & (deg >= 3) & (deg <= 5)),
        ("6+", te & (deg >= 6)),
    ]

    share = np.full(n, -1.0)
    nz = deg > 0
    share[nz] = same[nz] / deg[nz]
    hom_bins = [
        ("Isolated", te & (deg == 0)),
        ("0–0.25", te & nz & (share >= 0.0) & (share < 0.25)),
        ("0.25–0.5", te & nz & (share >= 0.25) & (share < 0.5)),
        ("0.5–0.75", te & nz & (share >= 0.5) & (share < 0.75)),
        ("0.75–1.0", te & nz & (share >= 0.75) & (share <= 1.0)),
    ]

    def _summarize(bins, group_col):
        rows = []
        for label, mask in bins:
            count = int(mask.sum())
            if count == 0:
                rows.append({
                    group_col: label,
                    "N (test)": 0,
                    "MLP acc (%)": "—",
                    "GCN acc (%)": "—",
                    "Gap (pp)": "—",
                    "Note": "empty",
                })
                continue
            m_accs = [float((p[mask] == y[mask]).mean()) for p in mlp_preds_list]
            g_accs = [float((p[mask] == y[mask]).mean()) for p in gcn_preds_list]
            mm, ms = mean_std(m_accs)
            gm, gs = mean_std(g_accs)
            rows.append({
                group_col: label,
                "N (test)": count,
                "MLP acc (%)": fmt_pct(mm, ms),
                "GCN acc (%)": fmt_pct(gm, gs),
                "Gap (pp)": f"{(gm - mm) * 100:+.2f}",
                "Note": "small group" if count < 20 else "",
            })
        return pd.DataFrame(rows)

    return _summarize(deg_bins, "Degree group"), _summarize(hom_bins, "Neighbor same-label share")


def cross_dataset_table(rows: list[dict]) -> pd.DataFrame:
    """Format cross-dataset summary table."""
    return pd.DataFrame(rows)
