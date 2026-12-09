# CS420 Project 2: Graph Neural Networks

Transductive node classification with Graph Neural Networks (MLP baseline, from-scratch GCN, `GCNConv`, and `GATConv`) on **Cora**, **CiteSeer**, and **PubMed**.

## Structure

```text
.
├── AI 24TT - Project 2.pdf   # Project specification
├── plan.md                   # Team plan, rules, and checklist
└── Source/
    ├── Cora.ipynb
    ├── CiteSeer.ipynb
    ├── PubMed.ipynb
    ├── utils.py              # Data loading, seeds, exploration plots, MLP baseline
    ├── gcn.py                # From-scratch GCN (no torch_geometric.nn)
    ├── models_pyg.py         # GCNConv, GATConv, tuning loop
    ├── evaluate.py           # Reports, confusion matrix, t-SNE, node-level analysis
    ├── results/              # Cached tuning/run results (CSV/JSON)
    └── requirements.txt
```

## Setup

```bash
pip install -r Source/requirements.txt
```

See [plan.md](plan.md) for the Day-1 rules (`SEEDS = [0..9]`, `NormalizeFeatures()`, `RUN_TUNING = False`), task ownership, and timeline.

## Submission Reminder

Package only `Source/` and `Report.pdf` into `StudentID1_StudentID2_StudentID3_StudentID4.zip`, and delete any downloaded `data/` folders before zipping.
