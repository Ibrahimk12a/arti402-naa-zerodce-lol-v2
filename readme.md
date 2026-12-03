# NAA-Zero-DCE: Noise-Aware Attention Curve Estimation for Low-Light Image Enhancement

[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-LOL--v2-2563EB)](#quantitative-benchmark-results-lol-v2)
[![Course](https://img.shields.io/badge/Course-ARTI%20402%20(Group%201)-2B3B5C)](#team-members-group-1)

Lightweight zero-reference low-light image enhancement built and benchmarked from scratch on **LOL-v2** (**Real** and **Synthetic**) in PyTorch as part of **ARTI 402: Deep Learning (Group 1)**, Artificial Intelligence Program, CCSIT, Imam Abdulrahman Bin Faisal University.

**Repository:** [https://github.com/Ibrahimk12a/arti402-naa-zerodce-lol-v2](https://github.com/Ibrahimk12a/arti402-naa-zerodce-lol-v2)

---

## Overview

Enhancing low-light photographs without paired ground-truth references (`No GT`) eliminates the need for tripod-aligned low/normal-light image pairs, but pixel-wise tone curve estimation amplifies hidden camera sensor noise in flat dark areas and can introduce greenish color casts. **NAA-Zero-DCE** addresses this by extending Zero-DCE with:

1. **Dual CBAM Attention (+708 parameters):** Embedded after deeper backbone feature layers (`e_conv4` and `e_conv5`) to separate structural features from shadow grain.
2. **Bounded Residual Denoising Head (+3,635 parameters):** A compact three-layer convolutional head (`6 -> 16 -> 16 -> 3`) inspecting `[I_curve, I]` and outputting a residual bounded to `[-0.15, 0.15]` via `0.15 * tanh(...)`.
3. **Edge-Preserving Dark-Region Noise Loss & Exposure Calibration (`E = 0.45`):** Combines a soft dark-region mask `M_dark` and gradient edge-stopping weights (`beta = 25.0`) with an indoor-calibrated exposure target `E = 0.45`, auxiliary curve loss, and detached `L1` fidelity regularization.

---

## Quantitative Benchmark Results (LOL-v2)

Evaluated at full native resolution on an **NVIDIA Tesla T4** GPU (`seed = 42`, `40` epochs):

| Dataset Split | Model | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ | Latency | Params | Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOL-v2 Real** | Supervised U-Net | 16.250 | 0.7383 | 0.2786 | 30.6 | 32.7 ms | 1,928,483 | 7.39 MB |
| **LOL-v2 Real** | Original Zero-DCE | 14.500 | 0.4537 | 0.5381 | 47.2 | 21.2 ms | 79,416 | 0.31 MB |
| **LOL-v2 Real** | **Proposed NAA-Zero-DCE** | **16.243** | **0.4986** | **0.4829** | **21.1** | **47.4 ms** | **83,759** | **0.33 MB** |
| **LOL-v2 Synthetic** | Supervised U-Net | 20.341 | 0.8488 | 0.1560 | 51.7 | 19.3 ms | 1,928,483 | 7.39 MB |
| **LOL-v2 Synthetic** | Original Zero-DCE | 12.429 | 0.6849 | 0.3800 | 80.7 | 12.4 ms | 79,416 | 0.31 MB |
| **LOL-v2 Synthetic** | **Proposed NAA-Zero-DCE** | **13.314** | **0.7249** | **0.3619** | **34.9** | **28.7 ms** | **83,759** | **0.33 MB** |

* **Real-Image Parity:** Achieves **16.243 dB** PSNR on LOL-v2 Real (**+1.743 dB** over Original Zero-DCE and within **0.007 dB** of Supervised U-Net) with **23.0× fewer parameters** and zero paired ground-truth supervision.
* **Shadow Noise Reduction:** Cuts local high-frequency total variation on a `128×128` LOL-v2 Real dark patch by **22.8%** (`0.1332` vs. `0.1725`) while reducing green tint (`0.508 -> 0.476`).

---

## Visual Results & Training Convergence

### Full-Resolution Visual Comparison (LOL-v2 Real)
![Full-Resolution Visual Comparison](outputs/visual_comparison.png)

### Zoomed 128×128 Dark-Region Inspection
![Zoomed Dark-Region Comparison](outputs/visual_zoom_comparison.png)

### 40-Epoch Training Loss Curves
![Training Loss Curves](outputs/training_curves.png)

---

## Repository Structure

```text
arti402-naa-zerodce-lol-v2/
├── README.md
├── ARTI402_Group1_NAA_Zero_DCE.ipynb                  # End-to-end training & benchmarking notebook
├── docs/
│   ├── ARTI402_Group1_NAA_Zero_DCE_IEEE_Final.pdf     # IEEE conference paper (PDF)
│   └── NAA-Zero-DCE Project Presentation (5).pptx     # Project presentation deck
└── outputs/
    ├── benchmark_results.csv                          # Quantitative evaluation metrics
    ├── training_curves.png                            # 40-epoch training loss curves
    ├── visual_comparison.png                          # Full-resolution visual comparison
    ├── visual_zoom_comparison.png                     # Zoomed 128×128 dark-region inspection
    ├── naa_zerodce.pth                                # NAA-Zero-DCE weights (0.33 MB)
    ├── zerodce.pth                                    # Original Zero-DCE weights (0.31 MB)
    └── unet.pth                                       # Supervised U-Net weights (7.39 MB)
```

---

## Team Members (Group 1)

* **Abdulrahman Alshaikh** — Team Leader
* **Abdulrahman AlHumam**
* **Ibrahim Alkhamis**
* **Abdulaziz Alobaidi**
* **Abdullah Alnasir**

## Acknowledgments

* **Institution:** Artificial Intelligence Program, College of Computer Science and Information Technology (CCSIT), Imam Abdulrahman Bin Faisal University.
* **Dataset & Baselines:** Built upon the **LOL-v2** benchmark and standard reference architectures (**Zero-DCE**, **U-Net**, and **CBAM**).
