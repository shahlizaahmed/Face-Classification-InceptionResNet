# 👤 Fine-Grained Face Classification using InceptionResNet-V1

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FaceNet](https://img.shields.io/badge/FaceNet--PyTorch-VGGFace2-00599C?style=for-the-badge)](https://github.com/timesler/facenet-pytorch)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

> **Deep Learning (CS-405) Project**  
> A high-performance, fine-grained multi-class face recognition and classification pipeline capable of identifying **7,000 distinct facial identities** using transfer learning with `InceptionResnetV1` (pretrained on `VGGFace2`).

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Dataset Architecture](#-dataset-architecture)
- [Model Architecture & Pipeline](#-model-architecture--pipeline)
- [Training & Performance Results](#-training--performance-results)
- [Repository Structure](#-repository-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Author](#-author)

---

## 🚀 Overview

Facial recognition across large-scale identity spaces presents severe fine-grained classification challenges due to high intra-class variability (lighting, posture, facial expressions) and low inter-class variance. 

This project implements a deep learning pipeline leveraging **InceptionResNet-V1** initialized with **VGGFace2** weights to classify **7,000 unique human face categories**. The model achieves an impressive **79.69% validation accuracy** across 7,000 classes.

---

## ✨ Key Features

- **Massive Identity Scale**: Classifies 7,000 distinct facial identities.
- **Pretrained Facial Representations**: Utilizes `InceptionResnetV1` trained on the extensive `VGGFace2` dataset.
- **Stratified Split**: Applied `StratifiedShuffleSplit` (80% train / 20% val) to guarantee balanced class distribution per identity.
- **Transfer Learning Optimization**: Customized classification head mapping 512-dimensional facial feature embeddings to 7,000 output classes with Adam optimizer and weight decay.
- **Robust Pipeline**: Includes end-to-end data loader preparation, automated model saving based on best validation score, and submission generation.

---

## 📊 Dataset Architecture

| Partition | Total Images | Classes / Identities | Ratio |
| :--- | :--- | :--- | :--- |
| **Training Set** | 112,000 | 7,000 | 80% |
| **Validation Set** | 28,000 | 7,000 | 20% |
| **Total** | **140,000** | **7,000** | **100%** |

### Preprocessing & Normalization
- **Image Resizing**: Transformed to $224 \times 224$ pixels.
- **Tensor Conversion**: Scaled pixel values to $[0.0, 1.0]$.
- **Normalization**: Normalized with standard ImageNet statistics:
  - $\mu = [0.485, 0.456, 0.406]$
  - $\sigma = [0.229, 0.224, 0.225]$

---

## 🧠 Model Architecture & Pipeline

```
Input Image (224x224x3)
       │
       ▼
InceptionResnetV1 Backbone (Pretrained on VGGFace2)
       │  512-dim Feature Vector
       ▼
Custom Classification Head (Linear Layer: 512 ➔ 7000)
       │
       ▼
Softmax Cross-Entropy Loss (7000 Classes)
```

### Hyperparameters
- **Backbone**: `InceptionResnetV1` (facenet-pytorch)
- **Pretrained Weights**: `vggface2`
- **Loss Function**: `nn.CrossEntropyLoss()`
- **Optimizer**: Adam ($\text{Learning Rate} = 10^{-3}$, $\text{Weight Decay} = 10^{-3}$)
- **Batch Size**: 256
- **Epochs**: 10

---

## 📈 Training & Performance Results

The model exhibited rapid convergence, reaching over 74% validation accuracy by Epoch 2 and peaking at **79.69% validation accuracy**.

| Epoch | Train Loss | Train Acc (%) | Val Loss | Val Acc (%) | Status |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 5.4609 | 24.97% | 2.8191 | 59.49% | 💾 Saved Best Model |
| **2** | 2.4859 | 68.31% | 2.0633 | 74.73% | 💾 Saved Best Model |
| **3** | 1.9812 | 76.68% | 1.8976 | 77.14% | 💾 Saved Best Model |
| **4** | 1.8789 | 78.15% | 1.8648 | 77.44% | 💾 Saved Best Model |
| **5** | 1.8407 | 78.65% | 1.7643 | 79.45% | 💾 Saved Best Model |
| **6** | 1.8152 | 79.00% | 1.7313 | 79.08% | |
| **7** | 1.8048 | 79.15% | 1.8024 | 78.44% | |
| **8** | 1.7853 | 79.41% | 1.7962 | 78.66% | |
| **9** | **1.7770** | **79.60%** | **1.7103** | **79.69%** | 🏆 **Best Model** |
| **10** | 1.7672 | 79.82% | 1.7519 | 79.29% | |

---

## 📁 Repository Structure

```
├── shahliza-assignment-final.ipynb    # Main PyTorch Training & Evaluation Notebook
├── Face_Classification_Report.pdf     # Detailed Project Report & Architectural Analysis
├── submission_Shahliza.csv            # Final Test Predictions for Kaggle Competition
├── .gitignore                         # Excluded cached files, checkpoints & environment
└── README.md                          # Project Documentation
```

---

## 🛠️ Installation & Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/shahlizaahmed/Face-Classification-InceptionResNet.git
cd Face-Classification-InceptionResNet
```

### 2. Install Dependencies
Ensure Python 3.10+ and PyTorch with CUDA support are installed:
```bash
pip install torch torchvision facenet-pytorch pandas scikit-learn pillow tqdm matplotlib
```

### 3. Run the Notebook
Open and run `shahliza-assignment-final.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab / Kaggle environment.

---

## 👩‍💻 Author

- **Shahliza Ahmed**
- **GitHub**: [@shahlizaahmed](https://github.com/shahlizaahmed)

---
*Developed as part of CS-405 Deep Learning Assignment 2.*
