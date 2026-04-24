# 🫀 Federated Learning for Cardiomegaly Detection (CheXpert)

> **EECE 7205 — Fundamentals of Computer Engineering | Northeastern University | Spring 2026**  
> Team 4: Soham Bopardikar · Naman Jinesh · Tanush Samaiya

---

## Overview

This project benchmarks four federated learning algorithms on **CheXpert** chest X-ray data for **binary cardiomegaly detection** (cardiomegaly vs. control), simulating a multi-hospital FL setting where patient data cannot be centralized under HIPAA.

The clinical motivation is direct: cardiomegaly screening relies on chest radiographs, but patient records are siloed across hospitals. FL enables collaborative model training without sharing raw images — transmitting only ~44 MB of model weights per round instead of gigabytes of patient imaging.

**Headline results:**
- **Centralized baseline (Optuna-tuned ResNet-18):** 85.62% accuracy · F1 = 0.856 · AUC-ROC = 0.921
- **Best FL result:** Ditto at α=1.0, c=10 → **90.1%** — beating centralized by **+4.5 pp** with full privacy
- **At α=10.0 (near-IID), all four FL algorithms exceed the centralized baseline by 1–3 pp**
- **Client dropout regularization:** Per-FedAvg improves from 89.4% → 91.4% at 30% dropout

---

## Results

### Centralized Baseline

| Metric | Value |
|--------|-------|
| Accuracy | **85.62%** |
| Macro F1 | 0.856 |
| AUC-ROC | **0.921** |
| Best epoch | 9 / 75 (early stop at epoch 19) |
| Architecture | ResNet-18 (~11.2M params) |

### Cross-Algorithm Accuracy (%) — Centralized = 85.62%

| Config | FedAvg | FedProx | Per-FedAvg | Ditto |
|--------|--------|---------|------------|-------|
| α=10.0, c=5 | 87.7 | 86.5 | 88.5 | 86.5 |
| α=10.0, c=10 | 87.2 | 88.5 | 87.8 | 87.8 |
| α=1.0, c=5 | 83.6 | 82.9 | 85.6 | 84.7 |
| α=1.0, c=10 | 89.4 | 87.8 | 89.4 | **90.1** ⭐ |
| α=0.1, c=5 | 80.7 | **82.2** | 73.6 | 74.5 |

> ⚠️ Config (α=0.1, c=10) excluded: Dirichlet partitioning produced zero-sample clients and is not a valid configuration.

**Key findings:**
1. **At α=10.0, all algorithms beat centralized** by 1–3 pp — FL ensemble diversity is a genuine benefit, not a trade-off
2. **Personalized methods win at α=1.0, c=10** — Ditto (90.1%) and Per-FedAvg (89.4%) outperform global methods; 10 clients × ~170 samples each provides sufficient data for meaningful local adaptation
3. **FedProx is most robust at α=0.1** (82.2%) — proximal regularization outperforms personalized methods under data starvation
4. **Data heterogeneity (α) dominates algorithm choice** — the α gap spans 8–16 pp vs. only 1–4 pp between algorithms at any fixed α

### Client Dropout Analysis — Per-FedAvg

| Dropout Rate | Best Config (α=1.0, c=10) Acc | Best Config F1 | Worst Config (α=0.1, c=5) Acc | Worst Config F1 |
|---|---|---|---|---|
| 0% (baseline) | 89.4% | 0.823 | 73.6% | 0.587 |
| 10% (1 dropped) | 90.3% | 0.836 | 74.9% | 0.630 |
| 30% (2 dropped) | **91.4%** | **0.868** | 90.4%* | 0.808* |

> *The 90.4% at 30% dropout on the worst config is likely a lucky round-sampling artifact, not a systematic improvement. The fundamental bottleneck at α=0.1 is extreme per-client class imbalance, not client availability.

**Interpretation:** Dropout improves the best config monotonically — excluding random client subsets each round injects stochastic variation into the aggregate gradient, acting like neural network dropout regularization. With 10 clients at 30% dropout, 7 remain active per round: sufficient for stable convergence.

---

## Algorithms

| Algorithm | Type | Key Mechanism | Tuned Hyperparameter | Selected Value |
|-----------|------|---------------|----------------------|----------------|
| **FedAvg** | Global baseline | Sample-weighted avg of local SGD updates | — | — |
| **FedProx** | Regularized FL | Adds proximal term `(μ/2)‖w − w_global‖²` to client loss | μ | 0.01 |
| **Per-FedAvg** | Personalized FL | MAML-based: learns initialization that adapts in one inner step | α_inner | 5×10⁻⁴ |
| **Ditto** | Personalized FL | Global model + per-client personalized model with proximal pull | λ | 0.1 |

Algorithm-specific hyperparameters tuned via **5-point grid search** on C3 (α=1.0, c=5, 20-round mini-runs) before full 50-round evaluation.

### Algorithm Behavior vs. Heterogeneity

| Regime | Best Algorithm | Reason |
|--------|---------------|--------|
| Near-IID (α=10.0) | Any — all beat centralized | FL ensemble diversity; data regime dominates |
| Moderate (α=1.0, c=10) | **Ditto / Per-FedAvg** | Sufficient data for meaningful local adaptation |
| Extreme non-IID (α=0.1) | **FedProx** | Proximal term stabilizes without requiring local data sufficiency |

---

## Dataset

**CheXpert** (Stanford, 224,316 chest radiographs) — binary task: cardiomegaly vs. control

### Curation Pipeline
1. **PA view only**: Posteroanterior projections retained (clinical gold standard; AP views overestimate cardiac size due to geometric magnification) → 65,240 images
2. **Balanced 1:1 sampling**: Equal cardiomegaly-positive and control cases → prevents class-imbalance bias
3. **Expert requalification**: All 2,436 images reviewed by a board-certified cardiologist with 40 years of experience (Decoodt et al., 2023) → replaces noisy NLP labels with reliable clinical diagnoses

### Final Split

| Class | Label | Train | Val | Total |
|-------|-------|-------|-----|-------|
| Cardiomegaly | 1 | 853 | 361 | 1,214 |
| Control (no finding) | 0 | 853 | 369 | 1,222 |
| **Total** | | **1,706** | **730** | **2,436** |

Images resized to 224×224, normalized to 3-channel float32 tensors using ImageNet statistics (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]).

### Dirichlet Partitioning

Data partitioned using **Dirichlet(α)** distribution across clients. Lower α = more non-IID (simulating hospitals with different patient demographics). A minimum of 10 samples per class per client is enforced.

| α | Scenario | Clinical Context | Expected Winner |
|---|----------|-----------------|----------------|
| 0.1 | Extreme non-IID | Cardiac ICU vs. general screening | Ditto / Per-FedAvg |
| 1.0 | Moderate | General hospital vs. cardiology centre | Slight pFL advantage |
| 10.0 | Near-IID | Large homogeneous academic network | FedAvg sufficient |

**Valid configurations** (α=0.1, c=10 excluded — produces zero-sample clients):

| ID | α | c | Scenario |
|----|---|---|----------|
| C1 | 10.0 | 5 | Near-IID, 5 hospitals |
| C2 | 10.0 | 10 | Near-IID, 10 hospitals |
| C3 | 1.0 | 5 | Moderate heterogeneity, 5 hospitals |
| C4 | 1.0 | 10 | Moderate heterogeneity, 10 hospitals |
| C5 | 0.1 | 5 | Extreme non-IID, 5 hospitals |

---

## Model Architecture

ResNet-18 (ImageNet pretrained), partially fine-tuned for binary classification:

- **Frozen:** `conv1`, `bn1`, `layer1` (~1.4M parameters) — low-level edge/texture features that transfer from ImageNet
- **Trainable:** `layer2`, `layer3`, `layer4`, `fc` (~9.8M parameters) — semantic and task-specific features
- **Head:** `Dropout(p=0.342) → Linear(512, 2)`
- **Total:** ~11.2M parameters · ~44 MB per communication round

Hyperparameters tuned via **Optuna TPE** (50 trials) on centralized training data, then transferred unchanged to all FL experiments for fair comparison:

| Parameter | Centralized | Federated |
|-----------|-------------|-----------|
| Optimizer | Adam | Adam |
| Learning rate | 3.05×10⁻⁴ | 3.05×10⁻⁴ |
| Weight decay | 1.73×10⁻⁴ | 1.73×10⁻⁴ |
| Dropout | 0.342 | 0.342 |
| Batch size | 32 | 32 |
| Max epochs / rounds | 75 (early stop) | 50 rounds |
| Local epochs / round | — | 3 |
| Early stopping | Patience 10 on F1 | None |
| Clients per round | — | 5 or 10 (full participation) |
| Seed | 42 | 42 |

---

## FL Configuration

```python
COMBINATIONS = [
    (10.0, 5), (10.0, 10),
    (1.0,  5), (1.0,  10),
    (0.1,  5),             # (0.1, 10) excluded — zero-sample clients
]

NUM_ROUNDS   = 50
LOCAL_EPOCHS = 3
BATCH_SIZE   = 32
NUM_CLASSES  = 2   # binary: cardiomegaly vs. control
```

Simulation via **PFLlib** (JMLR 2025) + **Flower** (`flwr[simulation]`) with Ray backend.  
Client resources: `num_cpus=1`, `num_gpus=0.25` (GPU time-slicing). Total simulations: ~36.

---

## GradCAM Interpretability

GradCAM applied to the best Per-FedAvg model (α=1.0, c=10, 89.4%) using ResNet-18 `layer4`. The importance weight for the k-th feature map:

$$\alpha_k^c = \frac{1}{H \times W} \sum_{i=1}^{H} \sum_{j=1}^{W} \frac{\partial y^c}{\partial A^k_{ij}}$$

Activations consistently concentrate on the **cardiac silhouette** — the pericardial boundary and adjacent mediastinum used by radiologists to assess the cardiothoracic ratio — confirming the FL model learned clinically meaningful features without accessing centralized patient data.

---

## Comparison with Prior Work

| Method | Architecture | AUC | Privacy | Multi-site | Het. Study |
|--------|-------------|-----|---------|-----------|-----------|
| Irvin et al. 2019 (CheXpert) | DenseNet-121 | 0.907 | ✗ | ✗ | — |
| Majdi et al. | DenseNet-121 fine-tuned | 0.920 | ✗ | ✗ | — |
| SSL (Nature BME 2022) | Self-supervised | 0.898 | ✗ | ✗ | — |
| Decoodt et al. 2023 | DenseNet-121 + QML | 0.900 | ✗ | ✗ | — |
| Müller et al. 2023 (FL) | CNN+Transformer | ~0.89 | ✓ | ✓ | No |
| **Ours — Centralized** | **ResNet-18** | **0.921** | **✗** | **✗** | **—** |
| **Ours — FL best (Ditto, α=1.0, c=10)** | **ResNet-18 + FL** | **≈0.90** | **✓** | **✓** | **Yes** |

**Novelty:** This is, to our knowledge, the first systematic evaluation of FedAvg, FedProx, Per-FedAvg, and Ditto on CheXpert cardiomegaly under controlled Dirichlet heterogeneity. We are the first to demonstrate that FL can exceed centralized cardiomegaly detection accuracy while preserving patient privacy.

---

## Repository Structure

```
.
├── utils_cardiomegaly.py        # Shared config, dataset, model, plotting
├── run_fedavg_cardiomegaly.py   # FedAvg implementation
├── fedprox_cardiomegaly.py      # FedProx (Li et al., MLSys 2020)
├── perfedavg_cardiomegaly.py    # Per-FedAvg (Fallah et al., NeurIPS 2020)
├── ditto_cardiomegaly.py        # Ditto (Li et al., ICML 2021)
├── prepare_cardiomegaly.py      # Dirichlet partitioning script
│
├── cardiomegaly_fl/             # Partitioned data (not tracked)
│   └── niid_alpha{α}_c{c}/
│       ├── train/{0..c-1}.npz
│       └── test/{0..c-1}.npz
│
├── csvs/                        # CheXpert path CSVs (not tracked)
│   ├── train_cardiomegaly.csv
│   ├── train_control.csv
│   ├── val_cardiomegaly.csv
│   └── val_control.csv
│
├── fedavg_cardio_results/       # Per-run CSVs + publication tables
├── fedprox_cardio_results/
├── perfedavg_cardio_results/
├── ditto_cardio_results/
│
├── fedavg_cardio_plots/         # Convergence curves + combined plots
├── fedprox_cardio_plots/
├── perfedavg_cardio_plots/
├── ditto_cardio_plots/
│
└── logs/                        # Full stdout logs per run
```

---

## Setup

```bash
pip install flwr[simulation] torch torchvision scikit-learn pandas matplotlib optuna pillow
```

Tested on Python 3.12, Flower 1.x, PyTorch 2.x. CUDA GPU recommended (Apple MPS also works).

---

## Data Preparation

Download CheXpert-v1.0-small and place the `valid/` and `train/` folders alongside the CSVs, then run:

```bash
python prepare_cardiomegaly.py
```

This creates `cardiomegaly_fl/niid_alpha{α}_c{c}/` for all 5 valid configurations.

---

## Running Experiments

### Sanity test (5 rounds)

```bash
python run_fedavg_cardiomegaly.py --test
python fedprox_cardiomegaly.py --test
python perfedavg_cardiomegaly.py --test
python ditto_cardiomegaly.py --test
```

### Single config

```bash
python run_fedavg_cardiomegaly.py --alpha 1.0 --clients 5
python fedprox_cardiomegaly.py --mu 0.01 --alpha 1.0 --clients 5
python perfedavg_cardiomegaly.py --alpha_inner 5e-4 --alpha 1.0 --clients 5
python ditto_cardiomegaly.py --lam 0.1 --alpha 1.0 --clients 5
```

### Full sweep (all 5 valid configs)

```bash
python run_fedavg_cardiomegaly.py
python fedprox_cardiomegaly.py --mu 0.01
python perfedavg_cardiomegaly.py --alpha_inner 5e-4
python ditto_cardiomegaly.py --lam 0.1
```

### Hyperparameter tuning (grid search on C3: α=1.0, c=5)

```bash
python fedprox_cardiomegaly.py --run_tune     # searches μ ∈ {0.001, 0.01, 0.1, 0.5, 1.0}
python perfedavg_cardiomegaly.py --run_tune   # searches α_inner ∈ {1e-4, 5e-4, 1e-3, 5e-3, 1e-2}
python ditto_cardiomegaly.py --run_tune       # searches λ ∈ {0.01, 0.1, 0.5, 1.0, 2.0}
```

### Resume interrupted runs

```bash
python run_fedavg_cardiomegaly.py --resume
```

### Client dropout experiments

```bash
# 10% dropout on best config (α=1.0, c=10)
python perfedavg_cardiomegaly.py --alpha_inner 5e-4 --alpha 1.0 --clients 10 --dropout 0.1

# 30% dropout on best config (α=1.0, c=10)
python perfedavg_cardiomegaly.py --alpha_inner 5e-4 --alpha 1.0 --clients 10 --dropout 0.3

# 30% dropout on worst config (α=0.1, c=5)
python perfedavg_cardiomegaly.py --alpha_inner 5e-4 --alpha 0.1 --clients 5 --dropout 0.3
```

---

## Practical Guidelines for Deployment

Based on our findings, for practitioners deploying FL for cardiomegaly detection:

1. **Prioritize hospital recruitment quality** — data heterogeneity (α) dominates algorithm choice; getting representative hospital partners matters more than algorithm selection
2. **Transfer Optuna-tuned hyperparameters** from centralized training; per-algorithm federated search is unnecessary and expensive
3. **Match algorithm to heterogeneity regime:**
   - Near-IID (large academic network): any algorithm works; FedAvg is simplest
   - Moderate non-IID (α≈1.0): use **Per-FedAvg** or **Ditto** for personalization benefit
   - Extreme non-IID (α=0.1, cardiac ICU vs. screening): use **FedProx** for stability
4. **Target c ≥ 10 clients** — larger federations are inherently more dropout-resilient and provide better personalization data
5. **Validate interpretability via GradCAM** before clinical deployment — confirm cardiac silhouette attention, not background artifacts

---

## Limitations

- Only ResNet-18 evaluated; DenseNet-121/ViT backbones may show different heterogeneity sensitivity
- FL simulation on a single machine omits real-world network latency, straggler effects, and Byzantine failures
- Privacy by design but not formal (ε,δ)-differential privacy; gradient inversion attacks remain a concern
- At α=0.1, single-class client test sets cause AUC-ROC computation artifacts (simulation artifacts, not model failures)
- Only binary classification studied; multi-label CheXpert extension is future work

---

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017 — **FedAvg**
- Li et al., *Federated Optimization in Heterogeneous Networks*, MLSys 2020 — **FedProx**
- Fallah et al., *Personalized Federated Learning with Theoretical Guarantees*, NeurIPS 2020 — **Per-FedAvg**
- Li et al., *Ditto: Fair and Robust Federated Learning Through Personalization*, ICML 2021 — **Ditto**
- Irvin et al., *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels*, AAAI 2019 — **Dataset**
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016 — **ResNet-18**
- Akiba et al., *Optuna: A Next-Generation Hyperparameter Optimization Framework*, KDD 2019 — **Optuna**
- Müller et al., *Federated learning for chest X-ray classification*, Scientific Reports 2023
- Zhao et al., *Federated Learning with Non-IID Data*, arXiv 2018 — **Client drift**
- Zhang et al., *PFLlib: Personalized Federated Learning Algorithm Library*, JMLR 2025 — **Framework**
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks*, ICCV 2017 — **GradCAM**
- Decoodt et al., *Quantum-Classical Hybrid Approach for Cardiomegaly Detection Using CheXpert*, 2023 — **Dataset curation**
- Beutel et al., *Flower: A Friendly Federated Learning Research Framework*, arXiv 2020
- Zhu et al., *Deep Leakage from Gradients*, NeurIPS 2019 — **Privacy limitations**

---

## Citation

```bibtex
@misc{cardiomegaly_fl_2026,
  title   = {Federated Learning for Privacy-Preserving Cardiomegaly Detection from Chest X-Rays},
  author  = {Bopardikar, Soham and Jinesh, Naman and Samaiya, Tanush},
  year    = {2026},
  note    = {EECE 7205 — Machine Learning Systems, Northeastern University.
             Code: https://github.com/bopardikarsoham/fl\_cardiomegaly}
}
```

---

*Built with [PFLlib](https://github.com/TsingZ0/PFLlib) · [Flower](https://flower.ai) · [PyTorch](https://pytorch.org) · [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) · [Optuna](https://optuna.org)*
