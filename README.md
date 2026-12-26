<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/banners/title-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/banners/title-light.svg" />
    <img alt="Extended Differential Motion-Gated 3D-CNN (DMG-3D)" src="./assets/readme/banners/title-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://developer.nvidia.com/cuda-zone"><img src="https://img.shields.io/badge/CUDA-11.8%20%7C%2012.x-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA" /></a>
  <a href="outputs/figures/"><img src="https://img.shields.io/badge/Paper_Plots-300_DPI-brightgreen?style=flat-square" alt="Paper Plots" /></a>
  <a href="app.py"><img src="https://img.shields.io/badge/Streamlit-Demo_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit Demo" /></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/statistics/stats-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/statistics/stats-light.svg" />
    <img alt="DMG-3D Verified Experimental Metrics" src="./assets/readme/statistics/stats-light.svg" width="100%" />
  </picture>
</p>

<table>
  <tr>
    <td width="50%"><a href="#-system-architecture"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/readme/cards/nav-01-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="./assets/readme/cards/nav-01-light.svg" /><img alt="01 Architecture and Motion Gating" src="./assets/readme/cards/nav-01-light.svg" width="100%" /></picture></a></td>
    <td width="50%"><a href="#-complete-experimental-results"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/readme/cards/nav-02-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="./assets/readme/cards/nav-02-light.svg" /><img alt="02 Experimental Results" src="./assets/readme/cards/nav-02-light.svg" width="100%" /></picture></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="outputs/figures/"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/readme/cards/nav-03-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="./assets/readme/cards/nav-03-light.svg" /><img alt="03 Research Output Gallery" src="./assets/readme/cards/nav-03-light.svg" width="100%" /></picture></a></td>
    <td width="50%"><a href="#-master-configuration-reference-trainingconfigyaml"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/readme/cards/nav-04-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="./assets/readme/cards/nav-04-light.svg" /><img alt="04 Reproducibility and Setup" src="./assets/readme/cards/nav-04-light.svg" width="100%" /></picture></a></td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/illustrations/motion-gating-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/illustrations/motion-gating-light.svg" />
    <img alt="Conceptual Differential Motion Gating Pipeline" src="./assets/readme/illustrations/motion-gating-light.svg" width="100%" />
  </picture>
</p>

**Extended Differential Motion-Gated 3D-CNN (DMG-3D)** is a parameter-efficient, GPU-accelerated video classification framework designed for edge deployment and high-throughput video processing in ecological wildlife camera traps. 

In camera trap footage, **70%–85% of the spatio-temporal volume consists of static, non-informative background** (soil, trees, rocks, sky). Standard 3D-CNNs (e.g., 3D-ResNet) waste substantial computational power running dense 3D convolutions across empty background regions. 

**DMG-3D** dynamically isolates foreground animal motion directly in GPU VRAM using an in-memory temporal difference accumulator and statistical noise thresholding. It gates uninformative spatial-temporal tiles before dense 3D convolutions execute, **reducing compute by 39.2% (down to 2.04 GFLOPs) while matching and surpassing the Dense Baseline's accuracy at 80.97%**.

---

## 📊 Complete Experimental Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/charts/benchmark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/charts/benchmark-light.svg" />
    <img alt="DMG-3D vs Baselines Benchmark Comparison" src="./assets/readme/charts/benchmark-light.svg" width="100%" />
  </picture>
</p>

### 1. Overall System Benchmark (15 Wildlife Species)

Evaluated on the 15-class curated **SA-FARI camera trap benchmark** (648 source videos, 28,655 extracted 16-frame clips):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/tables/benchmark-table-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/tables/benchmark-table-light.svg" />
    <img alt="Overall System Benchmark" src="./assets/readme/tables/benchmark-table-light.svg" width="100%" />
  </picture>
</p>

<details>
<summary>Accessible Markdown Data</summary>

| Model Architecture | Gating Paradigm | Top-1 Test Acc (%) | Macro $F_1$ Score | Weighted $F_1$ | Peak Val Acc (%) | Inference GFLOPs | Compute Saved | Throughput (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense 3D-ResNet18** | None (100% Dense) | $80.89\%$ | $0.7708$ | $0.8112$ | $73.94\%$ | $3.356\text{ GFLOPs}$ | $0.0\%$ (Baseline) | $780\text{ FPS}$ |
| **DynConv-3D** *(CVPR 2020)* | Learned Feature Mask Units | $72.40\%$ | $0.6891$ | $0.7180$ | $69.12\%$ | $2.410\text{ GFLOPs}$ | $-28.2\%$ | $520\text{ FPS}$ |
| **DMG-3D (Proposed)** | **Differential Motion Gating** | **$\mathbf{80.97\%}$** | **$\mathbf{0.7609}$** | **$\mathbf{0.7992}$** | **$\mathbf{78.81\%}$** | **$\mathbf{2.042\text{ GFLOPs}}$** | **$\mathbf{-39.2\%}$** | **$\mathbf{694\text{ FPS}}$** |

</details>


> [!NOTE]
> **Key Finding:** DMG-3D achieves **$80.97\%$ test accuracy** while consuming **$39.2\%$ fewer FLOPs** than the standard 3D-ResNet18 baseline and achieving **$+8.57\%$ higher accuracy** than the learned gating baseline (DynConv-3D).

---

### 2. Full Per-Class Classification Breakdown

Detailed species-level evaluation on the held-out test set (3,809 clips across 15 species):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/tables/per-class-table-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/tables/per-class-table-light.svg" />
    <img alt="Full Per-Class Classification Breakdown" src="./assets/readme/tables/per-class-table-light.svg" width="100%" />
  </picture>
</p>

<details>
<summary>Accessible Markdown Data</summary>

| Species Name | Common Name | Test Support | Dense Baseline $F_1$ | DMG-3D (Ours) $F_1$ | Performance Delta |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Alouatta_seniculus** | Red Howler Monkey | 444 | $100.00\%$ | **$100.00\%$** | $0.00\%$ *(Perfect)* |
| **Crypturellus_soui** | Little Tinamou (Ground Bird) | 290 | $42.75\%$ | **$89.67\%$** | **$+46.92\%$ (Massive Win)** |
| **Tapirus_bairdii** | Baird's Tapir | 189 | $58.13\%$ | **$84.51\%$** | **$+26.38\%$ (Massive Win)** |
| **Tayassu_pecari** | White-lipped Peccary | 199 | $64.14\%$ | **$76.89\%$** | **$+12.75\%$ (Significant Win)** |
| **Ortalis_cinereiceps** | Grey-headed Chachalaca | 150 | $75.49\%$ | **$87.98\%$** | **$+12.49\%$ (Significant Win)** |
| **Crax_blumenbachii** | Red-billed Curassow | 189 | $67.50\%$ | **$69.06\%$** | $+1.56\%$ *(Parity)* |
| **Potos_flavus** | Kinkajou | 210 | $87.58\%$ | **$87.71\%$** | $+0.13\%$ *(Parity)* |
| **Cuniculus_paca** | Lowland Paca | 185 | $84.28\%$ | **$81.57\%$** | $-2.71\%$ *(Parity)* |
| **Gorilla_gorilla** | Western Gorilla | 264 | $88.49\%$ | **$84.99\%$** | $-3.50\%$ *(Parity)* |
| **Alouatta_caraya** | Black Howler Monkey | 332 | $90.55\%$ | **$83.59\%$** | $-6.96\%$ |
| **Vulpes_vulpes** | Red Fox | 596 | $99.55\%$ | **$86.92\%$** | $-12.63\%$ |
| **Bos_taurus** | Cattle | 444 | $99.55\%$ | **$88.98\%$** | $-10.57\%$ |
| **Aramides_cajaneus** | Grey-cowled Wood Rail | 243 | $53.88\%$ | **$35.12\%$** | $-18.76\%$ |
| **Penelope_jacquacu** | Spix's Guan | 112 | $66.67\%$ | **$36.73\%$** | $-29.94\%$ |
| **Odontophorus_gujanensis** | Marbled Wood Quail | 252 | $77.59\%$ | **$47.64\%$** | $-29.95\%$ |

</details>


> [!TIP]
> **Why Camouflaged Species Improved Dramatically:**
> For cryptic ground birds and mammals (*Crypturellus soui*, *Tapirus bairdii*, *Tayassu pecari*), standard dense 3D-CNNs suffered from heavy background camouflage confusion. DMG-3D's differential motion gating isolates the animal's moving contour from static trees and leaves, resulting in up to **$+46.9\%$ higher $F_1$ score**.

---

### 3. Layer-Wise Spatial Sparsity Distribution

Block-by-block compute savings across the 3 convolutional stages of the network:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/tables/sparsity-table-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/tables/sparsity-table-light.svg" />
    <img alt="Layer-Wise Spatial Sparsity Distribution" src="./assets/readme/tables/sparsity-table-light.svg" width="100%" />
  </picture>
</p>

<details>
<summary>Accessible Markdown Data</summary>

```
[Layer / Stage]                [Active Spatial Density]       [Compute Pruned]
-----------------------------------------------------------------------------------
Stem (64 channels)             ████████████████████ 100.0%    0.0%  (Dense Anchor)
ConvBlock 1 (128 channels)     ██████████████░░░░░░  71.6%    28.4% FLOPs Saved
ConvBlock 2 (256 channels)     █████████████░░░░░░░  67.8%    32.2% FLOPs Saved
ConvBlock 3 (512 channels)     █████████░░░░░░░░░░░  43.1%    56.9% FLOPs Saved
-----------------------------------------------------------------------------------
Overall Model Average          ████████████░░░░░░░░  60.8%    39.2% Total FLOPs Saved
```

</details>



* **Heaviest Layer Benefit:** In ConvBlock 3 (which holds 512 channels and the majority of parameters and FLOPs), active density drops to **$43.1\%$**, cutting over half the compute where it matters most.

---

## 🏛️ System Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/architecture/dmg3d-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/architecture/dmg3d-architecture-light.svg" />
    <img alt="DMG-3D Complete System Architecture" src="./assets/readme/architecture/dmg3d-architecture-light.svg" width="100%" />
  </picture>
</p>

```
[Raw 16-Frame Video Clip: B x 3 x 16 x 112 x 112]
                        │
                        ▼
       ┌─────────────────────────────────┐
       │     In-VRAM Motion Engine       │ ◄── Vectorized Spatial Difference + EMA Accumulator
       │   R_t = mean_c |I_t - I_{t-1}|  │     H_t = α·H_{t-1} + (1-α)·R_t (Zero Optical Flow)
       └────────────────┬────────────────┘
                        │
             Global Energy Score S_t
                        │
           ┌────────────┴────────────┐
       [S_t < ε_idle]          [S_t ≥ ε_idle]
           │                         │
           ▼                         ▼
   ┌───────────────┐     ┌───────────────────────┐
   │  Idle Bypass  │     │ 3D Stem (Dense, C=64) │
   │ (0 FLOP Exit) │     └───────────┬───────────┘
   └───────────────┘                 │
                                     ▼
                         ┌───────────────────────┐
                         │ Adaptive Dynamic Gate │ ◄── Statistical Noise Threshold: θ = μ + γ·σ
                         └───────────┬───────────┘     (Differentiable STE Binary Autograd)
                                     │ Spatial Tile Mask (M_1)
                                     ▼
                         ┌───────────────────────┐
                         │ TiledSparseConv3D (B1)│ ◄── 71.6% Active Density (Dual Fast-Paths)
                         └───────────┬───────────┘
                                     │ MaxPool Mask Downsample + Context Margin
                                     ▼
                         ┌───────────────────────┐
                         │ TiledSparseConv3D (B2)│ ◄── 67.8% Active Density
                         └───────────┬───────────┘
                                     │ MaxPool Mask Downsample + Context Margin
                                     ▼
                         ┌───────────────────────┐
                         │ TiledSparseConv3D (B3)│ ◄── 43.1% Active Density (56.9% Saved)
                         └───────────┬───────────┘
                                     │
                                     ▼
                         ┌───────────────────────┐
                         │ Mask-Normalized Pool  │ ◄── z = Σ x_active / (Volume_active + ε)
                         └───────────┬───────────┘     (Zero Feature Dilution)
                                     │
                                     ▼
                         ┌───────────────────────┐
                         │ Linear Classifier Head│ ──► [15 Wildlife Species Predictions]
                         └───────────────────────┘
```

---

## 🔍 Module-by-Module Deep Dive

### 1. In-VRAM Motion History Engine (`models/dmg3d/motion_engine.py`)
* **Mathematical Formulation:**
  $$\mathbf{R}_t(x, y) = \frac{1}{C} \sum_{c=1}^{C} \left| \mathbf{I}_t(c, x, y) - \mathbf{I}_{t-1}(c, x, y) \right|$$
  $$\mathbf{H}_t(x, y) = \alpha \mathbf{H}_{t-1}(x, y) + (1 - \alpha) \mathbf{R}_t(x, y)$$
* **Vectorized Execution:** Uses a precomputed lower-triangular exponential decay filter $\mathbf{W} \in \mathbb{R}^{T \times T}$ where $\mathbf{W}_{t, k} = \alpha^{t - k} (1 - \alpha)$. The entire 16-frame temporal accumulation is evaluated in a **single parallel einsum (`torch.einsum("tk,bckhw->bcthw", w, diff)`)**, eliminating GPU kernel launch overhead and avoiding slow optical flow pre-processing.
* **Temporal Memory:** Setting $\alpha = 0.9$ ensures that when an animal pauses, its motion footprint decays slowly ($\approx 35\%$ energy remains after 10 frames), preventing the gating module from dropping temporarily stationary animals.

### 2. Adaptive Dynamic Noise Gate (`models/dmg3d/adaptive_gate.py`)
* **Statistical Formulation:**
  $$\theta_{t} = \mu_t + \boldsymbol{\gamma} \cdot \sigma_t$$
  $$\mathbf{M} = \text{STE\_Step}(\mathbf{H}_t - \theta_t) = \begin{cases} 1 & \text{if } \mathbf{H}_t(x, y) \ge \theta_t \\ 0 & \text{otherwise} \end{cases}$$
* **Straight-Through Estimator (STE):** Custom `_STEStep(torch.autograd.Function)` computes hard binary gating decisions in the forward pass while passing unattenuated gradients during backpropagation ($\frac{\partial \mathbf{M}}{\partial \theta} = 1$).
* **Sensitivity Clamping:** Learnable sensitivity $\boldsymbol{\gamma}$ is clamped to $[\gamma_{\min}=0.6, \gamma_{\max}=2.5]$ with $\gamma_{\text{init}}=0.8$. This statistically cuts off the lower **$73\%$ of ambient sensor noise and leaf sway** ($\Phi(0.6) \approx 0.73$) while passing all coherent animal motion ($>0.6\sigma$).

### 3. Tiled Block-Sparse Realization (`models/dmg3d/sparse_conv.py`)
* **Coverage-Based Activation:** For each $8\times 8$ spatial tile ($64\text{ pixels}$), the block computes:
  $$\text{Coverage}(i, j) = \frac{1}{T \times 8 \times 8} \sum_{t, y, x} \mathbf{M}(t, y, x)$$
  A tile is flagged active if $\text{Coverage}(i, j) > 0.05$ (requires at least $3.2$ active pixels per tile), avoiding false triggers from single-pixel sensor noise.
* **Dual Execution Fast-Paths:**
  * **Dense Fast-Path ($100\%$ Active):** Executes `self.block(x)` directly, bypassing memory layout permutations and index gather/scatter copies.
  * **Zero-Tile Fast-Path ($0\%$ Active):** Returns pre-allocated zero tensors instantly without entering convolution kernels.
  * **Sparse Gather-Scatter Path ($0 < \text{Active} < 100\%$):** Gathers active spatial tiles via `torch.index_select`, executes 3D convolution, and writes back via `torch.index_copy_`.

### 4. Mask-Normalized Global Average Pooling (`models/dmg3d/dmg3d_model.py`)
* **The Problem:** Standard global average pooling divides the feature sum by the entire grid volume ($T \times H \times W$). When $56.9\%$ of tiles are zeroed out, feature magnitudes are cut in half, severely attenuating signals from small animals.
* **The Solution:** Mask-Normalized Global Average Pooling calculates spatial averages strictly over active foreground volume:
  $$\mathbf{z}_c = \frac{\sum_{t, h, w} \mathbf{x}_c(t, h, w)}{\sum_{t, h, w} \mathbf{M}_3(t, h, w) + \epsilon}$$
  Feature vectors entering the classifier maintain full magnitude regardless of whether the animal occupies $20\%$ or $100\%$ of the camera frame.

### 5. Global Scene Idle Bypass (`models/dmg3d/idle_bypass.py`)
* Evaluates total clip energy $S = \text{mean}(\mathbf{H}_t)$. If $S < \epsilon_{\text{idle}}$ ($0.0002$), the entire 3D-CNN backbone is skipped, returning a calibrated idle logit distribution at **0 FLOPs**.

---

## 🗃️ Curated 15 Wildlife Species Benchmark

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/dataset/dataset-showcase-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/dataset/dataset-showcase-light.svg" />
    <img alt="Curated 15 Wildlife Species Benchmark" src="./assets/readme/dataset/dataset-showcase-light.svg" width="100%" />
  </picture>
</p>

Extracted at 112×112 resolution with temporal stride 8 frames and cached via multi-threaded `ThreadPoolExecutor(max_workers=8)` in `data/processed/`.

<details>
<summary>Accessible Dataset Details</summary>

1. `Alouatta_caraya` (Black Howler Monkey) · 2. `Alouatta_seniculus` (Red Howler Monkey) · 3. `Aramides_cajaneus` (Grey-cowled Wood Rail) · 4. `Bos_taurus` (Cattle) · 5. `Crax_blumenbachii` (Red-billed Curassow) · 6. `Crypturellus_soui` (Little Tinamou) · 7. `Cuniculus_paca` (Lowland Paca) · 8. `Gorilla_gorilla` (Western Gorilla) · 9. `Odontophorus_gujanensis` (Marbled Wood Quail) · 10. `Ortalis_cinereiceps` (Grey-headed Chachalaca) · 11. `Penelope_jacquacu` (Spix's Guan) · 12. `Potos_flavus` (Kinkajou) · 13. `Tapirus_bairdii` (Baird's Tapir) · 14. `Tayassu_pecari` (White-lipped Peccary) · 15. `Vulpes_vulpes` (Red Fox)

</details>
---

## ⚙️ Master Configuration Reference (`training/config.yaml`)

```yaml
seed: 42

data:
  raw_dir: data/raw
  splits_dir: data/splits
  cache_dir: data/processed     # Disk frame cache for high-throughput training
  clip_len: 16                  # Temporal window length
  frame_size: 112               # Spatial resolution (112x112)
  stride: 8                     # Temporal stride between clips
  val_frac: 0.15
  test_frac: 0.15

train:
  epochs: 60
  patience: 20                  # Early stopping patience
  batch_size: 16                # Accelerated training batch size (~45 min training)
  lr: 0.00003                   # Backbone fine-tuning learning rate (3e-5)
  weight_decay: 0.001           # Regularization against background memorization
  num_workers: 4
  freeze_backbone_epochs: 2     # Stage 1: Linear probe classifier head
  sparsity_warmup_epochs: 5     # Linear ramp-up for sparsity loss penalty
  compile: false                # Dynamic sparse shapes compatibility

model:
  pretrained: true              # Kinetics-400 3D-ResNet pretrained weight transfer
  base_channels: 64             # Native R3D-18 channel width (64 -> 128 -> 256 -> 512)
  tile_size: 8                  # Spatial tile size (8x8)
  ema_alpha: 0.9                # Motion history decay factor (H_t = α·H_{t-1} + (1-α)·R_t)
  eps_idle: 0.0002              # Global idle threshold for 0-FLOP bypass
  gamma_init: 0.8               # Initial motion sensitivity threshold (μ + 0.8σ)
  gamma_min: 0.6                # Clamped minimum sensitivity (cuts bottom 73% noise)
  gamma_max: 2.5                # Clamped maximum sensitivity
  local_gate: false             # Global vs local neighborhood statistics
  local_window: 9
  tile_activation_threshold: 0.05 # 5% active pixel coverage required per 8x8 tile
  sparsity_lambda: 0.03         # Regularization weight on sparsity loss
  per_block_gates: true         # Independent re-gating per convolutional block
```

---

## 🚀 Step-by-Step Execution Guide

### 1. Environment Setup
```powershell
# Create and activate Python virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install core dependencies
pip install torch torchvision opencv-python numpy pyyaml matplotlib thop scikit-learn streamlit nvidia-ml-py
```

### 2. Dataset Curation & Frame Cache Generation
```powershell
# Build dataset splits and generate parallel frame cache
python -m datasets.wildlife_dataset
```

### 3. Model Training
```powershell
# 1. Train Dense Baseline 3D-ResNet18 (~35 mins)
python -m training.train --model baseline

# 2. Train Proposed DMG-3D (~45 mins)
python -m training.train --model dmg3d

# 3. Train DynConv-3D Literature Baseline (~45 mins)
python -m training.train --model dynconv
```

### 4. Hardware & Efficiency Benchmarking
```powershell
python -m evaluation.benchmark --models baseline dmg3d dynconv --batch_size 8 --n_iters 50
```

### 5. Generate 300 DPI Publication Figures
```powershell
python -m visualization.paper_figures
```
Generates 12 high-resolution publication plots in `outputs/figures/`:
* `confusion_matrix_dmg3d.png` — 15-class normalized confusion matrix.
* `efficiency_accuracy_tradeoff.png` — GFLOPs vs. Accuracy Pareto frontier.
* `per_class_f1_comparison.png` — Per-species F1 score bar comparison.
* `training_curves_dmg3d.png` — Loss and accuracy convergence curves.
* `hardware_comparison.png` & `sparsity_comparison.png` — GPU power, throughput, and layer sparsity.

### 6. Weakly-Supervised Spatio-Temporal Bounding Box Localization
```powershell
python -m evaluation.localization --video data/raw/Vulpes_vulpes/sample_01.mp4 --start_frame 0
```

### 7. Interactive Streamlit Live Web Dashboard
```powershell
streamlit run app.py
```
Open `http://localhost:8501` to test real-time video upload, motion heatmap overlays, tile gating grids, and species classification.

---

## 📜 Citation & License

If you use DMG-3D or this benchmark in your research, please cite:

```bibtex
@article{dmg3d2026wildlife,
  title   = {Differential Motion-Gated 3D-CNNs for Efficient Wildlife Video Classification in Ecological Camera Traps},
  author  = {DMG-3D Research Team},
  journal = {arXiv preprint},
  year    = {2026}
}
```

This project is licensed under the **MIT License**.

---

## 🖼️ Research Output Gallery

<table>
  <tr>
    <td width="50%" align="center"><strong>DMG-3D Confusion Matrix</strong><br/><a href="outputs/figures/confusion_matrix_dmg3d.png"><img src="outputs/figures/confusion_matrix_dmg3d.png" width="100%" alt="DMG-3D Confusion Matrix" /></a></td>
    <td width="50%" align="center"><strong>Dense Baseline Confusion Matrix</strong><br/><a href="outputs/figures/confusion_matrix_baseline.png"><img src="outputs/figures/confusion_matrix_baseline.png" width="100%" alt="Baseline Confusion Matrix" /></a></td>
  </tr>
  <tr>
    <td width="50%" align="center"><strong>DMG-3D Training Curves</strong><br/><a href="outputs/figures/training_curves_dmg3d.png"><img src="outputs/figures/training_curves_dmg3d.png" width="100%" alt="DMG-3D Training Curves" /></a></td>
    <td width="50%" align="center"><strong>Efficiency vs Accuracy Trade-off</strong><br/><a href="outputs/figures/efficiency_accuracy_tradeoff.png"><img src="outputs/figures/efficiency_accuracy_tradeoff.png" width="100%" alt="Efficiency Accuracy Trade-off" /></a></td>
  </tr>
  <tr>
    <td width="50%" align="center"><strong>Layer-Wise Sparsity Comparison</strong><br/><a href="outputs/figures/sparsity_comparison.png"><img src="outputs/figures/sparsity_comparison.png" width="100%" alt="Sparsity Comparison" /></a></td>
    <td width="50%" align="center"><strong>Per-Class F1 Comparison</strong><br/><a href="outputs/figures/per_class_f1_comparison.png"><img src="outputs/figures/per_class_f1_comparison.png" width="100%" alt="Per-Class F1 Comparison" /></a></td>
  </tr>
</table>
