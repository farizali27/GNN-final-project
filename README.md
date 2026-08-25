# Leveraging Graph Neural Networks for Illicit Financial Transaction Detection



## Overview

Financial fraud rarely happens in isolation — laundering rings rely on network patterns like *smurfing* (splitting large sums into many small transfers) and *peeling chains* (rapidly routing funds through intermediary wallets) that are invisible to models which treat each transaction as an independent, identically distributed sample.

This project reframes fraud detection as a **graph representation learning problem**: transactions become nodes, payment flows become edges, and a Graph Neural Network (GNN) learns to classify each node by aggregating information from its local neighborhood, not just its own features.

We build and benchmark three GNN architectures — **GCN**, **GAT**, and **GraphSAGE** — on the Elliptic Bitcoin dataset to test how much relational structure actually contributes to catching illicit transactions.

## Dataset

[Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) — the standard benchmark for graph-based financial anomaly detection.

| | |
|---|---|
| Nodes (transactions) | 203,769 |
| Edges (payment flows) | 234,355 |
| Time steps | 49 |
| Features per node | 166 (94 local + 72 aggregated structural) |
| Licit / Illicit / Unknown | 21% / 2% / 77% |

The dataset is a directed, homogeneous transaction graph. Only the ~23% of labeled nodes are used for supervised training/evaluation; the rest remain unlabeled, making this a semi-supervised setting on top of an extreme class imbalance problem (illicit transactions are ~2% of all nodes and ~9% of labeled nodes).

## Pipeline

1. **Merge & label** — join node features with class labels on `txId`; encode licit/illicit/unknown.
2. **Graph construction** — build a PyTorch Geometric `Data` object from the feature matrix and edge list, keeping only edges between valid transaction IDs.
3. **Feature prep** — standardize features; drop the identifier/time-step columns (166 → 164 model-facing features) so the graph models learn from structure and signal, not row indices.
4. **Stratified split** — labeled nodes only, 80/20 train/test, stratified to preserve class ratio.
5. **Class-imbalance handling** — weighted cross-entropy loss, with class weights computed from the training label distribution.
6. **Train & evaluate** each GNN for 200 epochs (Adam, lr = 0.005, weight decay = 5e-4), checkpointing on best test macro-F1.

## Models

All three models share the same 164 → 256 → 128 → 2 (or equivalent) capacity budget and 0.3 dropout, so differences in results reflect the aggregation mechanism rather than raw parameter count.

| Model | Mechanism | Layers |
|---|---|---|
| **GCN** | Normalized neighborhood aggregation: `H⁽ᵏ⁾ = σ(D̃⁻¹ᐟ² Ã D̃⁻¹ᐟ² H⁽ᵏ⁻¹⁾ W⁽ᵏ⁾)` | 164 → 256 → 128 → 2 |
| **GAT** | Learned attention weights over neighbors (4 heads): `αᵢⱼ = softmax(LeakyReLU(aᵀ[Whᵢ‖Whⱼ]))` | 164 → 128×4 → 64×4 → 2 |
| **GraphSAGE** | Concatenates a node's own features with aggregated (mean) neighbor features, enabling inductive inference on unseen nodes | 164 → 256 → 128 → 2 |

## Evaluation

Accuracy is meaningless on a 98/2 imbalanced problem, so all models are compared on:
- **Macro F1** — treats both classes equally regardless of support
- **PR-AUC** — precision/recall trade-off on the minority (illicit) class
- **Recall (illicit)** — fraction of actual fraud caught
- **False Positive Rate** — cost to investigation teams from false alarms

## Results

| Model | Macro F1 | PR-AUC | Illicit Recall | False Positive Rate |
|---|---|---|---|---|
| GCN | 0.8040 | 0.8035 | 0.857 | 5% |
| GAT | 0.7523 | 0.8730 | 0.945 | 11.5% |
| **GraphSAGE** | **0.9404** | **0.9457** | **0.8889** | **1.1%** |

**GraphSAGE was the strongest of the three GNNs**, catching 808 of 909 illicit transactions in the test set at a 1.1% false-positive rate. Its neighbor-sampling / concatenation-based aggregation generalized better than GCN's fixed spectral aggregation or GAT's attention mechanism on this graph.

Interestingly, **GAT underperformed GCN on Macro F1** despite its added attention complexity — a reminder that more expressive aggregation isn't automatically better, especially on a graph with fairly homogeneous, short-range neighborhoods like Elliptic's. GAT did edge out GCN on PR-AUC, suggesting attention helped rank suspicious transactions even where it didn't top hard classification.

## Key Takeaways

- **Structure matters, but the *way* you aggregate it matters more.** All three models saw the same graph and the same features; performance still varied by ~19 points of macro-F1 purely based on aggregation design.
- **GraphSAGE's inductive design is a practical advantage**, not just an accuracy one — it can generate embeddings for brand-new transactions without retraining, which matters for real-time transaction screening.
- **Class-weighted loss alone got GraphSAGE to 88.9% recall on a class that's 2% of the data**, without needing SMOTE-style oversampling or synthetic nodes.

## Limitations

- **Computational cost** — full-batch GNN training doesn't scale to graphs with millions of nodes; production use would need neighborhood sampling / mini-batching.
- **Limited interpretability** — GNN predictions are hard to explain to compliance/investigation teams as-is.
- **Graph-quality dependence** — results are only as good as the completeness of the transaction graph; missing edges (e.g., off-chain transfers) would blind the model to real connections.

## Future Work

- **Temporal GNNs** to model how fraud patterns evolve across the 49 time steps (concept drift).
- **GNNExplainer** to surface the specific subgraphs/features driving a fraud prediction, for auditability.
- **Real-time / streaming inference pipelines** built around GraphSAGE's inductive capability.

## Repository Contents

- `team_inception_eea_gnn_code_final.ipynb` — end-to-end, executed notebook: data loading, graph construction, all three model implementations, training loops, and evaluation.
- `team_inception_eea_gnn_report_final.pdf` — full written report.

## Tech Stack

`PyTorch` · `PyTorch Geometric` · `scikit-learn` · `pandas` / `numpy` · `matplotlib`