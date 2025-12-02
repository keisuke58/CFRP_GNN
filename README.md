Research_CFRP_JAXA🚀
Congratulations on the acceptance of your paper in Frontiers in Materials! This is a significant achievement, especially given the innovative integration of FEM and Graph Neural Networks for aerospace applications.


# Defect Localization in Perforated CFRP Interstage Structures using FEM and GNN

[![Publication](https://img.shields.io/badge/Journal-Frontiers%20in%20Materials-red)](https://www.frontiersin.org/journals/materials)
[![Status](https://img.shields.io/badge/Status-Accepted-success)]()
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-PyTorch%20Geometric-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)

This repository contains the official PyTorch implementation of the research paper: **"Development of Defect Localization Method for Perforated Carbon-fiber-reinforced Plastic Specimens Using Finite Element Method and Graph Neural Network."**

[cite_start]This work has been accepted for publication in **Frontiers in Materials** (Section: Computational Materials Science) [cite: 4545-4550].

## 📝 Abstract

Carbon-fiber-reinforced plastic (CFRP) is indispensable in aerospace structures, such as rocket interstages, due to its high specific stiffness. However, defects like delamination can compromise structural integrity. [cite_start]This study proposes a novel **3D defect localization method** that integrates **Graph Neural Networks (GNN)** with **Finite Element Method (FEM)** simulations[cite: 4552].

[cite_start]Specifically, the model utilizes the **Distribution of the Sum of Principal Stresses on the Surface (DSPSS)**—a parameter measurable via infrared stress imaging—to predict the 3D location of internal defects[cite: 4553]. [cite_start]By modeling the CFRP mesh topology as a graph and utilizing a **Graph Attention Network (GAT)**, the proposed method achieves robust localization of defects (macro-averaged F1-score of 61%) in complex perforated structures, predicting both planar positions and depth layers even under simulated experimental noise [cite: 4555-4556].

## 🚀 Key Features

* **Graph Attention Network (GATv2):** Uses a dual-head GAT architecture (`DualHeadGATv2`) to process irregular FEM meshes directly.
* [cite_start]**Physics-Informed Input:** Utilizes DSPSS (Sum of Principal Stresses) as the primary feature, bridging the gap between numerical analysis and infrared thermography experiments[cite: 4553].
* **Noise Robustness:** The training pipeline includes noise injection (simulating experimental thermal noise) to ensure the model generalizes well to real-world measurement conditions.
* **Ordinal Focal Loss:** Implements a custom loss function (`OrdinalFocalLoss`) to handle class imbalance (defect vs. non-defect nodes) and the ordinal nature of depth layer prediction.

## 📂 Repository Structure

```text
.
├── code/
│   └── GNN_noise_each_0913_all.py   # Main training and evaluation script
├── data/                            # (Placeholder) Directory for .npy FEM data
├── models/                          # Directory for saving trained model weights
├── results/                         # Output logs, confusion matrices, and TensorBoard logs
├── requirements.txt                 # Python dependencies
└── README.md


🛠️ Installation
1. Prerequisites
Ensure you have Python 3.8+ and CUDA-enabled GPU.

2. Install Dependencies
It is recommended to use a virtual environment.

Bash
# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch Geometric (PyG)
pip install torch_geometric pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

# Install other requirements
pip install numpy pandas matplotlib seaborn scikit-learn tqdm tensorboard
⚙️ Configuration & Usage
The main training logic is contained in GNN_noise_each_0913_all.py.

1. Data Preparation
This model requires pre-processed FEM data in .npy format:

Coordinates: normalized_x_2layer.npy, normalized_y_2layer.npy, normalized_z_2layer.npy

Edges: hole_edges_2layer_best.npy (Adjacency matrix for the mesh)

Labels & Features: DSPSS distribution files and corresponding One-Hot encoded labels.

2. Updating Paths
Before running, open GNN_noise_each_0913_all.py and update the CONFIG dictionary at the top of the file to match your local directory structure:

Python
CONFIG = {
    "LABEL_DIR": "./data/labels",
    "COORDS_X_PATH": "./data/normalized_x_2layer.npy",
    # ... update other paths accordingly
    "BASE_OUTPUT_DIR": "./results",
}
3. Training
To train the model with noise injection (e.g., intensity 0.3):

Bash
python GNN_noise_each_0913_all.py
Note: You may need to adjust os.environ["CUDA_VISIBLE_DEVICES"] inside the script depending on your GPU setup.

📊 Results
The model outputs:

Training History: Loss and F1-score curves.

Confusion Matrices: Visualizing classification performance across 19 classes (18 defect layers + 1 intact).

TensorBoard Logs: For interactive visualization of training metrics and predicted stress maps.

@article{Nishioka2025CFRP,
  title={Development of Defect Localization Method for Perforated Carbon-fiber-reinforced Plastic Specimens Using Finite Element Method and Graph Neural Network},
  author={Nishioka, Keisuke and Kojima, Yuta and Saito, Toshiya and Kawakami, Kosuke and Washiya, Masahito and Muramatsu, Mayu},
  journal={Frontiers in Materials},
  section={Computational Materials Science},
  year={2025},
  note={Manuscript ID: 1652484},
  publisher={Frontiers Media S.A.}
}


👥 Authors & Affiliations
Keisuke Nishioka (1)

Yuta Kojima (1)

Toshiya Saito (2)

Kosuke Kawakami (2)

Masahito Washiya (2)

Mayu Muramatsu (3)

(1) Graduate School of Science and Technology, Keio University (2) Japan Aerospace Exploration Agency (JAXA) (3) Faculty of Science and Technology, Keio University

🙏 Acknowledgments
This research was conducted in collaboration with the Japan Aerospace Exploration Agency (JAXA), Research Unit IV, Research and Development Directorate. We thank the Multiphysics Materials Computation (MMC) Research Group for their support.
