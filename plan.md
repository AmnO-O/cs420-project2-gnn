# CS420 Project 2: Graph Neural Networks — Team Plan

**Central question:** Does knowing who is connected to whom help us classify better than using node features alone?

**Setting:** Transductive node classification. All nodes, edges and features are visible during training. Only training labels are used in the loss, validation labels only for model selection, test labels only for final evaluation.

---

## 0. Read this first

- **Bonus:** the project description has **no bonus section**. All 100% comes from the required items. Optional extras are in Section 11; do them only after everything required is finished.
- **Duration:** about 3 weeks. This plan assumes work starts **Wed 9 Dec 2026** and the deadline is around **Tue 29 Dec 2026**. Replace these dates with the real ones.
- **Oral interview:** instructors may interview members. Everyone must understand the whole project, not only their own part (Section 9).
- **Plagiarism or dishonesty:** zero for the course. Cite every source and record AI usage.

## 1. Grading map

| Component | Weight |
|---|---|
| Cora analysis | 30% |
| CiteSeer analysis | 25% |
| PubMed analysis | 25% |
| Cross-dataset comparison | 10% |
| Well-structured, formatted notebooks | 10% |

Inside **each** dataset:

| Criterion | Weight | Owner |
|---|---|---|
| Exploring the graph | 15% | C |
| MLP baseline | 10% | C |
| GCN from scratch | 25% | A |
| Library GNNs + tuning | 15% | B |
| Experiment 1: depth and over-smoothing | 10% | A |
| Experiment 2: fewer labels | 5% | C |
| Classification report, confusion matrix, t-SNE | 10% | D |
| Insights | 10% | D |

## 2. Team roles

Each member owns a **task across all three datasets**, not one dataset each. This avoids writing the same code three times and keeps results comparable.

| Member | Student ID / Name | Role | Main responsibilities | Reviews | Est. hours |
|---|---|---|---|---|---|
| **A** | ______ | GCN core | `gcn.py`, normalized adjacency, sanity check, training curves, Experiment 1 | B | ~20 |
| **B** | ______ | Library models + integration | GCNConv, GAT, tuning, owns the 3 notebooks, `requirements.txt`, final clean run | A | ~21 |
| **C** | ______ | Data + baseline | `utils.py`, graph exploration, MLP baseline, Experiment 2 | D | ~20 |
| **D** | ______ | Evaluation + report | Final comparison, reports, confusion matrices, t-SNE, node-level analysis, cross-dataset, Report.pdf, submission | C | ~21 |

Hours are rough estimates. Each member also **writes the report section for their own tasks**; D edits and assembles.

## 3. Repository structure and shared rules

```
StudentID1_StudentID2_StudentID3_StudentID4/
├── Source/
│   ├── Cora.ipynb
│   ├── CiteSeer.ipynb
│   ├── PubMed.ipynb
│   ├── utils.py          # C: data, seeds, MLP, plots for exploration
│   ├── gcn.py            # A: from-scratch GCN (no torch_geometric.nn)
│   ├── models_pyg.py     # B: GCNConv, GAT, tuning loop
│   ├── evaluate.py       # D: reports, t-SNE, node-level analysis
│   ├── results/          # saved CSV/JSON of tuning and runs
│   └── requirements.txt
└── Report.pdf
```

The layout follows the example on page 9 of the project description. `results/` holds the saved tuning tables and is submitted with the code.

**Agree on these on Day 1** (changing them later means rerunning everything):

1. **Seeds:** `SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`. Seed `random`, `numpy`, `torch` and `MLPClassifier(random_state=...)`. Print the list in every notebook and in the report.
2. **Every reported accuracy is mean ± std over these 10 seeds**, unless the spec says otherwise. Use the sample std (`ddof=1`) everywhere.
3. **Split:** standard public split from `Planetoid`. Never modify `data.train_mask`, `val_mask`, `test_mask`. Experiment 2 creates **new** masks.
4. **Features:** use the same `X` for every model. Proposed: `transform=NormalizeFeatures()` (row normalization). State this in the report.
5. **GCN details, identical for own GCN and GCNConv:** dropout on the input of each layer; Glorot initialization and zero bias; weight decay on the first layer only; keep the epoch with the best validation accuracy out of 200.
6. **Common run output:** every training function returns `{seed, best_epoch, val_acc, test_acc}`. With `return_artifacts=True` it also returns `history`, `predictions` and `hidden` (taken at the best epoch, in evaluation mode). Turn this on for final runs only, **never inside tuning loops**, to save memory.
7. **No test-set decisions.** Hyperparameters, epochs and "best run" are all chosen by validation accuracy.
8. **Git:** A, C, D write functions in `.py` files; only B edits notebook structure, to avoid merge conflicts. Others send B their markdown explanations or edit one at a time.

## 4. Detailed tasks

### 4.1 Exploring the graph (C) — spec 2.1

- [ ] Load with the standard split, masks unchanged.
- [ ] Report: nodes, **undirected** edges, features, classes, average degree (`2|E| / n`).
- [ ] Plot class distributions for **whole graph, train, validation, test** (4 plots or one grouped chart in percentages).
- [ ] Plot degree distribution with a log scale; **comment on its shape** (long tail, few hubs).
- [ ] Report number of connected components, size of the largest, number of isolated nodes (`networkx`; add all `n` nodes before the edges, or isolated nodes are lost).
- [ ] **Explain** how a GCN classifies an isolated node compared with an MLP: with only the self-loop, `Â_ii = 1`, so the node gets no neighbor information and behaves like an MLP on its own features, but with weights learned from the whole graph. Write this for all three datasets, even though Cora and PubMed have no isolated nodes.
- [ ] Plot a small subgraph (2-hop neighborhood of a randomly chosen node, fixed seed), nodes colored by label, with a legend. If the node is isolated or the subgraph is unreadable, pick another seed and say so.
- [ ] Compute edge homophily `h` (count each undirected edge once) and **explain** what it says about the usefulness of the graph. Compare with the value expected for random labels, `Σ p_c²`.

### 4.2 MLP baseline (C) — spec 2.2

- [ ] `sklearn.neural_network.MLPClassifier`, **training-node features only**, no edges.
- [ ] Tune on validation: hidden units `{16, 64, 128, 256}` × `alpha {1e-4, 1e-3, 1e-2, 1e-1, 1}`, 10 seeds each.
- [ ] Loop over the grid manually. Do **not** use `early_stopping=True` (it splits the training set) or `GridSearchCV` with default refit (it can retrain on validation nodes).
- [ ] Set `max_iter` high enough to converge.
- [ ] Table of validation results (mean ± std); report selected values and **test** mean ± std.

### 4.3 GCN from scratch (A) — spec 2.3

Allowed: PyTorch tensors, `torch.nn.Parameter`, `torch.nn.Linear`, autograd, `torch.optim`. **Forbidden:** `torch_geometric.nn` and any GNN library.

- [ ] Build `Â = D̃^-1/2 (A + I) D̃^-1/2` yourself from `data.edge_index` (make symmetric, remove duplicates, add self-loops, compute degrees, normalize).
- [ ] Store as `torch.sparse_coo_tensor`, call `.coalesce()`, multiply with `torch.sparse.mm`.
- [ ] **Explain the memory calculation** in the report: 19,717² × 4 bytes (float32) = 1,555,040,356 bytes ≈ 1.5 GB. Sparse: (88,648 + 19,717) non-zeros × 20 bytes ≈ 2.2 MB.
- [ ] Model: `Z = softmax(Â ReLU(Â X W0) W1)`. Make the number of layers `L` a parameter (needed for Experiment 1). Apply **ReLU only between layers**, never to the output, so `L = 1` is just `Â X W0`. Dropout stays on the input of each layer (Section 3, rule 5), including when `L = 1`.
- [ ] Loss: cross-entropy on **training nodes only**. `F.cross_entropy` takes raw logits, so do not apply softmax first.
- [ ] Early stopping / model selection by validation accuracy.
- [ ] Config: 16 hidden, dropout 0.5, lr 0.01, weight decay 5e-4, Adam, 200 epochs.
- [ ] **Sanity check** on a 4-node graph with edges (0,1), (0,2), (1,2), (2,3). Degrees with self-loops are 3, 3, 4, 2. Expected:

```
Â = [[0.3333, 0.3333, 0.2887, 0     ],
     [0.3333, 0.3333, 0.2887, 0     ],
     [0.2887, 0.2887, 0.2500, 0.3536],
     [0     , 0     , 0.3536, 0.5000]]
```

   Compare with `torch.allclose` and show the hand calculation in the notebook.
- [ ] Plot **training loss, training accuracy, validation accuracy** per epoch for one run (measure training accuracy with dropout off).
- [ ] Report test mean ± std over 10 seeds.
- [ ] Write the short implementation description: how `Â` is built and stored.

### 4.4 Library models and tuning (B) — spec 2.4

- [ ] Two-layer `GCNConv` model with the **same configuration** as A's.
- [ ] Compare test accuracy with A's GCN. **If the gap is more than 2 points, find and explain the reason.** Check: dropout placement, initialization, bias, weight decay on which layer, self-loops/normalization, feature preprocessing, epoch selection.
- [ ] At least one other architecture: **GAT** (`GATConv`, 8 heads in layer 1).
- [ ] Tune **each** library model on validation:

| Hyperparameter | Values |
|---|---|
| Hidden units | GCN: 16, 64. GAT (per head): 8, 16 |
| Dropout | 0.5, 0.7 |
| Learning rate | 0.005, 0.01 |
| Weight decay | 5e-4, 5e-3 |

16 configurations × 10 seeds = 160 runs per model per dataset. Keep at least two values for **each** of the four hyperparameters, or that one is not being tuned.

- [ ] Present a tuning table, select the **best mean validation accuracy**, report the chosen values.
- [ ] Save results to `results/` after every configuration (Colab can disconnect).
- [ ] Add a flag `RUN_TUNING = False`. The notebook then loads the saved table; if the file is missing or the flag is `True`, it reruns the grid. Say this in a markdown cell.

**Estimated tuning time** (both library models, timed on a 2-core CPU from 20-epoch runs; Colab will differ):

| Dataset | Time for the 16-configuration grid |
|---|---|
| Cora | ~1 h |
| CiteSeer | ~3 h |
| PubMed | ~3.5 h |

### 4.5 Experiment 1: depth and over-smoothing (A) — spec 2.5

- [ ] `L ∈ {1, 2, 4, 8, 16}`, all other settings fixed at the base config. No residual connections or other tricks in the main experiment.
- [ ] For each `L`: mean ± std test accuracy over 10 seeds.
- [ ] Average cosine similarity of final output vectors (logits, evaluation mode) over **10,000 random pairs** with `i ≠ j`, same pairs for every `L`, averaged over seeds. State that logits are used.
- [ ] Plot **both quantities against L**.
- [ ] **Explain using Figure 1:** each layer adds one hop; with many layers, neighborhoods overlap heavily, so repeated averaging makes representations alike. Report what you actually observe, including if the similarity curve is not monotonic, and consider training difficulty at depth 8 and 16.

### 4.6 Experiment 2: fewer labels (C, using A's GCN) — spec 2.5

- [ ] `k ∈ {1, 2, 5, 10, 20}` labeled nodes per class, sampled **only from nodes outside validation and test**.
- [ ] Validation and test sets unchanged.
- [ ] Resample per seed; give the MLP and GCN **the same** sampled nodes.
- [ ] Keep hyperparameters fixed across `k`: the MLP's selected values and the base configuration for own GCN.
- [ ] Plot both mean test accuracies against `k` **on one chart**, with std error bars. Also tabulate the gap `GCN − MLP`.
- [ ] **Answer:** for which `k` does the graph help the most, and why?

### 4.7 Performance evaluation and comparison (D) — spec 2.6

- [ ] **One table** with test mean ± std: MLP (tuned), own GCN (base config), GCNConv (base config), GCNConv (tuned), GAT (tuned). The 2-point check in 4.4 compares the two base-config GCNs.
- [ ] `classification_report` and `confusion_matrix` for the **best run of the MLP** and the **best run of own GCN** (best = highest validation accuracy).
- [ ] t-SNE of the **output of the first GCN layer** and of the **MLP hidden layer**, colored by true label, same t-SNE settings and seed.
  - `MLPClassifier` does not return hidden activations. Compute `relu(X @ coefs_[0] + intercepts_[0])`.
- [ ] Interpret the reports, matrices and t-SNE plots; compare all models.
- [ ] **Which classes** does the graph help or hurt: per-class F1 difference (GCN − MLP), most confused class pairs.
- [ ] **Which nodes:** test accuracy of MLP vs GCN, **mean ± std over 10 seeds**, grouped by:
  - degree: 0, 1–2, 3–5, 6+
  - share of neighbors with the same label: 0–0.25, 0.25–0.5, 0.5–0.75, 0.75–1 (isolated nodes separate)
  - show the number of nodes in each group.
  - **Empty groups:** show `—` instead of computing (Cora and PubMed have no `degree = 0` nodes). Flag very small groups; CiteSeer's isolated group has only 12 test nodes.

### 4.8 Cross-dataset comparison (D, with all)

- [ ] Table: dataset, homophily `h`, number of labeled nodes (140 / 120 / 60), label rate, MLP accuracy (mean ± std), own GCN accuracy (mean ± std), improvement.
- [ ] **Relate the improvement to homophily and number of labeled nodes.** Use Experiment 2 to separate the two effects. Three datasets show a pattern but cannot prove a cause; say so.

## 5. Dataset notes

Build **Cora end to end first**, then reuse the same code by changing the dataset name. Every task above must appear in **all three** notebooks, with commentary written for that dataset (do not copy Cora's text).

| Dataset | Watch out for |
|---|---|
| Cora | Reference dataset; fix all bugs here |
| CiteSeer | 48 isolated nodes; 15 all-zero feature rows; many small components; tuning is nearly as slow as PubMed (3,703 features) |
| PubMed | Sparse `Â` is essential; slowest tuning (run on Colab or overnight); t-SNE on 19,717 nodes takes longer; only 60 training nodes |

**Reference values to catch bugs.** Edges and homophily were computed from the `Planetoid` data. Accuracies are approximate, from published work; always report your own numbers.

| Dataset | Undirected edges | Homophily | MLP test | GCN test |
|---|---|---|---|---|
| Cora | 5,278 | 0.810 | ~55–60% | ~80–82% |
| CiteSeer | 4,552 | 0.736 | ~47–60% | ~69–72% |
| PubMed | 44,324 | 0.802 | ~71–74% | ~78–80% |

## 6. Timeline

| Dates | A | B | C | D | Milestone |
|---|---|---|---|---|---|
| 9–10 Dec | `Â` builder, sanity check | Repo, notebook skeleton, environment | `utils.py`, data loading, seeds | Report template, result format | Day-1 rules agreed |
| 11–13 Dec | GCN training, curves | GCNConv, 2-point check | Exploration, MLP | Evaluation functions | Core models run on Cora |
| 14–16 Dec | Experiment 1 | GAT, tuning | Experiment 2 | Reports, t-SNE, node analysis | **Cora complete** |
| 17–20 Dec | Run CiteSeer, PubMed parts | Tuning on both, assemble notebooks | Run CiteSeer, PubMed parts | Run CiteSeer, PubMed parts | **All 3 notebooks have results** |
| 21–23 Dec | Report sections | Report sections | Report sections | Cross-dataset, assembly | **Report draft** |
| 24–27 Dec | Cross-review B | Cross-review A, clean run | Cross-review D | Cross-review C, formatting | **Freeze 27 Dec** |
| 28–29 Dec | Buffer | Buffer | Buffer | Zip and submit | **Submitted** |

Meet twice a week (30 minutes): Sunday and Wednesday.

## 7. Report outline (Report.pdf)

1. Member information (student ID, full name, etc.)
2. Work assignment table with tasks and **completion rate** per member
3. Introduction and experimental setup (splits, seeds, preprocessing, environment)
4. GCN implementation: how `Â` is built and stored, memory calculation, sanity check
5. Cora: results and insights for tasks 2.1–2.6
6. CiteSeer: same
7. PubMed: same
8. Cross-dataset comparison
9. Conclusion: answer the central question
10. References
11. Appendix: **how Generative AI was used and the key prompts**

Rules:
- All visualizations **must be in the notebooks**. Statistical results and insights **must be in the report**.
- Export to PDF. Check every page: **no cut-off figures or tables**.

Work assignment table for the report (score = group score × completion rate):

| Student ID | Full name | Assigned tasks | Completion |
|---|---|---|---|
| | | 2.3, Experiment 1 | __% |
| | | 2.4, notebook integration, requirements | __% |
| | | 2.1, 2.2, Experiment 2 | __% |
| | | 2.6, cross-dataset, report, submission | __% |

Starting references: Kipf & Welling (ICLR 2017); Yang, Cohen & Salakhutdinov (ICML 2016); Veličković et al. (ICLR 2018); Hamilton, Ying & Leskovec (NeurIPS 2017). Add every tutorial and repository you use. If you use this plan, mention it in the AI appendix.

## 8. Final quality checklist (B and D)

**Notebooks (10% of grade)**
- [ ] Python, using PyTorch, PyTorch Geometric and scikit-learn
- [ ] Same section numbering and structure in all three (consistent, not bloated); each task has a professional markdown explanation
- [ ] `requirements.txt` with versions, tested in a **fresh** environment
- [ ] Restart and Run All succeeds on CPU or free Colab (no GPU needed), with `RUN_TUNING = False` and the saved files in `results/`
- [ ] Saved **with all outputs pre-run** (tables, metrics, plots) so the instructor does not need to re-run; every plot has a title, axis labels and legend
- [ ] Visualizations present in the notebooks **and** key plots included in `Report.pdf`
- [ ] Seeds visible

**Submission**
- [ ] Name: `StudentID1_StudentID2_StudentID3_StudentID4.zip` (or `.rar`, `.7z`)
- [ ] Contains `Source/` and `Report.pdf` (analysis, cross-dataset comparison, work table with completion rates, answer to central question, AI prompt appendix)
- [ ] **No downloaded datasets** (delete `data/` and caches)
- [ ] If larger than 20 MB, upload to Google Drive and share a **public** link (test access in incognito)
- [ ] Nothing modified after the deadline

## 9. Oral interview preparation

On 26 Dec, each member explains **someone else's** part. Everyone should be able to answer:

- Why add self-loops? Why use symmetric normalization?
- Why is a GCN with `Â = I` the same as an MLP?
- What does transductive mean? Why is using test node features not label leakage here?
- Why must test labels not be used for tuning?
- How does GAT differ from GCN?
- What causes over-smoothing?
- How does a GCN treat an isolated node?
- What does homophily tell us, and when would a GCN hurt?
- Why 10 seeds?

## 10. Risks

| Risk | Action |
|---|---|
| Tuning too slow (CiteSeer, PubMed) | Start by 17 Dec, save results per configuration, run on Colab or overnight |
| GCN and GCNConv differ by > 2 points | Compare settings in Section 3, rule 5, one at a time |
| Everyone waits for shared code | Agree function names on Day 1; use temporary stubs |
| A member falls behind | Raise it at the next meeting; the reviewer helps; record real completion |
| Report left to the end | Write each section as soon as its results exist |

## 11. Optional extras (not graded by the spec, only if time remains)

- GraphSAGE as a second extra architecture
- Residual connections in Experiment 1 to see whether they reduce over-smoothing
- Compare symmetric normalization with row normalization

Keep any extra clearly labeled so it does not confuse the required results.

## 12. Requirement coverage check

Tick each row only when it is done for **Cora (Co), CiteSeer (Ci) and PubMed (Pu)**.

| Spec | Requirement | Plan | Owner | Co | Ci | Pu |
|---|---|---|---|---|---|---|
| 2 | 10 seeds, mean ± std, seeds reported | 3 | All | ☐ | ☐ | ☐ |
| 2.1 | Basic statistics | 4.1 | C | ☐ | ☐ | ☐ |
| 2.1 | Class distributions (all, train, val, test) | 4.1 | C | ☐ | ☐ | ☐ |
| 2.1 | Degree distribution + comment | 4.1 | C | ☐ | ☐ | ☐ |
| 2.1 | Components, largest, isolated + explanation | 4.1 | C | ☐ | ☐ | ☐ |
| 2.1 | Subgraph colored by label | 4.1 | C | ☐ | ☐ | ☐ |
| 2.1 | Homophily ratio + explanation | 4.1 | C | ☐ | ☐ | ☐ |
| 2.2 | MLP, tune hidden units and alpha, test accuracy | 4.2 | C | ☐ | ☐ | ☐ |
| 2.3 | Own GCN, no GNN library, sparse `Â` | 4.3 | A | ☐ | ☐ | ☐ |
| 2.3 | Memory calculation explained | 4.3 | A | – | – | ☐ |
| 2.3 | Sanity check, training curves | 4.3 | A | ☐ | ☐ | ☐ |
| 2.4 | GCNConv comparison, explain gap > 2 points | 4.4 | B | ☐ | ☐ | ☐ |
| 2.4 | Second architecture | 4.4 | B | ☐ | ☐ | ☐ |
| 2.4 | Tune 4 hyperparameters, table, chosen values | 4.4 | B | ☐ | ☐ | ☐ |
| 2.5 | Experiment 1: accuracy, cosine similarity, plots, explanation | 4.5 | A | ☐ | ☐ | ☐ |
| 2.5 | Experiment 2: k labels, one chart, explanation | 4.6 | C | ☐ | ☐ | ☐ |
| 2.6 | Summary table of all models | 4.7 | D | ☐ | ☐ | ☐ |
| 2.6 | Classification report + confusion matrix (MLP, own GCN) | 4.7 | D | ☐ | ☐ | ☐ |
| 2.6 | t-SNE (GCN and MLP) | 4.7 | D | ☐ | ☐ | ☐ |
| 2.6 | Insights by class and by node type | 4.7 | D | ☐ | ☐ | ☐ |

Project-wide:

| Spec | Requirement | Plan | Owner | Done |
|---|---|---|---|---|
| 2.6 | Cross-dataset comparison | 4.8 | D | ☐ |
| 3.1 | Python stack, runs on CPU/Colab, outputs saved, `requirements.txt` | 8 | B | ☐ |
| 3.2 | Member info, work table, completion rates | 7 | D | ☐ |
| 3.2 | GCN implementation description | 4.3, 7 | A | ☐ |
| 3.2 | PDF with no cut-off content | 7 | D | ☐ |
| 3.2 | References and AI-usage appendix with prompts | 7 | All | ☐ |
| 3.3 | Archive name, structure, no datasets, 20 MB rule | 8 | D | ☐ |
| 5 | Everyone ready for oral interview | 9 | All | ☐ |
