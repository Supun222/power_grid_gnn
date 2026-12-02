# ⚡ Power Grid Cascading Failure Risk Assessment with Graph Neural Networks

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-Graph%20ML-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)
[![Dataset License: CC BY 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

An end-to-end **PyTorch Geometric** deep learning pipeline for real-time **cascading failure risk assessment** in electrical power grids. By embedding domain-specific transmission line physics directly into Graph Neural Network (GNN) message passing, this project predicts whether an initial $N-k$ line outage will cascade into unmet consumer electricity demand (**Demand Not Served, DNS > 0**) in milliseconds—serving as a fast decision-support layer for grid contingency screening and automated outage recovery (**FLISR**).

---

## 📌 Motivation

When a transmission line fails, electrical power redistributes immediately across the remaining network. If neighboring lines exceed their thermal ratings, they trip as well—triggering a **cascading blackout**. While physics-based AC cascading failure simulators provide accurate assessments, they are computationally expensive for screening thousands of operating scenarios in real time.

Electrical grids are natural graphs (buses = nodes, transmission lines = edges). However, **grid topology alone is not enough**. Our experiments across both the **IEEE 24-Bus** and **UK Power Grid** benchmarks demonstrate that incorporating transmission line physics and a **learned loading-based message gate** drastically reduces missed blackout events.

---

## 🏗️ Model Architectures

We evaluate three tiered graph-level binary classification architectures under identical training, validation, and test splits (2 message-passing layers, 32 hidden dimensions, ReLU, Dropout $0.2$, Global Mean Pooling, Adam optimizer at $lr = 0.001$, Binary Cross-Entropy loss):

![Loading-Gated Edge-Aware GNN Architecture](assets/architecture_loading_gated_gnn.webp)

1. **Baseline GCN (`GCNConv`)**
   - Uses grid connectivity and 3 bus (node) features: **Net Active Power**, **Net Apparent Power**, and **Voltage Magnitude**.
   - Treats all connected transmission lines equally without edge attributes.

2. **Edge-Aware GNN (`NNConv`)**
   - Incorporates 4 transmission line (edge) features: **Active Power Flow ($P_{ij}$)**, **Reactive Power Flow ($Q_{ij}$)**, **Line Reactance ($X_{ij}$)**, and **Line Rating ($LR_{ij}$)**.
   - Uses edge-conditioned weight networks to modulate messages based on line physics.

3. **Proposed Loading-Gated Edge-Aware GNN**
   - Explicitly computes a physics-informed **loading proxy** for each active transmission line:
     $$S_{ij} = \sqrt{P_{ij}^2 + Q_{ij}^2}, \quad r_{ij} = \frac{S_{ij}}{LR_{ij}}, \quad z_{ij} = \log(1 + r_{ij})$$
   - Feeds $z_{ij}$ into a lightweight per-layer gate MLP ($1 \to 8 \to 1$, adding only **50 trainable parameters** total):
     $$g_{ij}^{(l)} = 2\sigma\left(\text{MLP}^{(l)}(z_{ij})\right)$$
   - Scales edge-conditioned messages dynamically ($m_{j \to i}^{(l)} = g_{ij}^{(l)} [h_j^{(l)} W^{(l)}(e_{ij})]$), initialized at $g = 1$ so training starts smoothly from the edge-aware baseline.

<!-- Uncomment once you add your architecture diagram to assets/ -->
<!-- ![Loading-Gated GNN Architecture](assets/architecture.png) -->

---

## 📊 Benchmark Results

All splits use `GroupShuffleSplit` (70% train / 15% validation / 15% test, seed `42`) grouped by operating-condition bus fingerprints to prevent data leakage. Feature standardization is fit strictly on the training set.

### 1. UK Power Grid Benchmark (9,856 Unseen Test Scenarios)
*Severe class imbalance: **318** cascading failure events (3.2%) vs. **9,538** safe scenarios.*

| Model | Test Loss | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Avg. Precision | Missed Blackouts (FN) | False Alarms (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline GCN** | 0.0425 | 98.02% | 81.54% | 50.00% | 0.6199 | 0.9848 | 0.8345 | 159 / 318 | 36 |
| **Edge-Aware GNN (`NNConv`)** | 0.0011 | 99.96% | **100.00%** | 98.74% | 0.9937 | **0.999996** | **0.9999** | 4 / 318 | **0** |
| **Loading-Gated GNN** | 0.0014 | **99.96%** | 99.68% | **99.06%** | **0.9937** | 0.999992 | 0.9998 | **3 / 318** | 1 |

### 2. IEEE 24-Bus Benchmark (3,311 Unseen Test Scenarios)
*Class distribution: **588** cascading failure events (17.8%) vs. **2,723** safe scenarios.*

| Model | Test Loss | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Avg. Precision | Missed Blackouts (FN) | False Alarms (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline GCN** | 0.3213 | 87.92% | 70.26% | 55.44% | 0.6198 | 0.8653 | 0.6843 | 262 / 588 | 138 |
| **Edge-Aware GNN (`NNConv`)** | 0.0683 | 98.76% | **95.97%** | 97.11% | 0.9653 | 0.9958 | 0.9753 | 17 / 588 | **24** |
| **Loading-Gated GNN** | 0.0697 | **98.82%** | 95.22% | **98.30%** | **0.9674** | **0.9967** | **0.9761** | **10 / 588** | 29 |

### Key Takeaways
- **Topology alone underfits:** On the UK grid, the Baseline GCN achieved 98.02% accuracy but missed **50% of actual blackouts** (159/318).
- **Line physics are critical:** Adding edge-conditioned message passing reduced test BCE loss by nearly **40x** on the UK grid and cut missed blackouts from 159 down to 4.
- **Loading-gated scaling boosts safety recall:** Adding just 50 parameters for the physics-informed loading gate further reduced missed cascading failures by **41.2%** on IEEE 24-Bus (17 $\to$ 10) and **25.0%** on the UK Grid (4 $\to$ 3).

### Learning Curves (UK Power Grid)
| Baseline GCN | Edge-Aware GNN | Loading-Gated GNN |
| :---: | :---: | :---: |
| ![GCN Learning Curves](assets/learning_curves_gcn.png) | ![Edge-Aware Learning Curves](assets/learning_curves_edge_aware.png) | ![Loading-Gated Learning Curves](assets/learning_curves_loading_gate.png) |

---

## 📁 Repository Structure

```text
power-grid-cascading-failure-gnn/
├── assets/
│   ├── learning_curves_gcn.png
│   ├── learning_curves_edge_aware.png
│   └── learning_curves_loading_gate.png
├── data/                        # Ignored by Git (download from PowerGraph)
│   └── uk/
│       └── raw/
│           ├── Bf.mat
│           ├── Ef.mat
│           ├── blist.mat
│           └── of_reg.mat
├── graph_powergrid_2.ipynb      # Main PyTorch Geometric training & evaluation notebook
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start (Local Execution)

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/power-grid-cascading-failure-gnn.git
cd power-grid-cascading-failure-gnn
```

### 2. Set Up the Environment (Miniconda3 Recommended)
```bash
conda create -n powergrid python=3.12 -y
conda activate powergrid
```

Install PyTorch (with CUDA if you have an NVIDIA GPU, or CPU-only from [pytorch.org](https://pytorch.org/get-started/locally/)):
```bash
# Example for NVIDIA GPU (CUDA 12.8):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install PyTorch Geometric and remaining dependencies:
pip install -r requirements.txt
```

### 3. Download the Dataset
1. Download `dataset_cascades.zip` from the official [PowerGraph-Datasets/PowerGraph-Graph](https://github.com/PowerGraph-Datasets/PowerGraph-Graph) repository.
2. Extract the desired grid (`uk/raw/` or `ieee24/raw/`) containing `Bf.mat`, `Ef.mat`, `blist.mat`, and `of_reg.mat` into `data/uk/raw/`.

### 4. Run the Notebook
Open `graph_powergrid_2.ipynb` in **VS Code** or **Jupyter Notebook**, select the `powergrid` kernel, and run all cells. Checkpoints (`best_model.pt`), metrics (`test_metrics.json`), predictions (`.csv`), and learning curves (`.png`) are saved automatically under `results/`.

---

## 📜 Dataset Attribution & License

This project uses the **IEEE 24-Bus** and **UK** cascading failure subsets from the **PowerGraph** benchmark dataset:
> A. Varbella, K. Amara, B. Gjorgiev, M. El-Assady, and G. Sansavini, *"PowerGraph: A power grid benchmark dataset for graph neural networks,"* Advances in Neural Information Processing Systems (NeurIPS), vol. 37, 2024.

- **Dataset License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Modifications Made:** Raw MATLAB `.mat` files (`Bf.mat`, `Ef.mat`, `blist.mat`, `of_reg.mat`) were converted into PyTorch Geometric `Data` objects with zero-based branch indexing, removed initial-outage branches (edges with all-zero attributes), bidirectional edges, training-split feature standardization, and binary DNS targets ($y = 1$ if $\text{DNS} > 0$, else $0$).

---

## 👥 Authors

- **Don Supun Gunasekara**
- **Mineth Edirisinghe**