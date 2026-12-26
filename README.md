# 6G Edge-Friendly Quantized CSI Compression

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://6g-quantized-csi-compression.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![NVIDIA Sionna](https://img.shields.io/badge/NVIDIA-Sionna%202.2.1-76b900.svg)](https://nvlabs.github.io/sionna/)

An asymmetric deep autoencoder framework for **6G Massive MIMO Channel State Information (CSI) feedback compression** on standardized **3GPP CDL-A (28 GHz)** channels. Designed for resource-constrained mobile User Equipment (UE), this pipeline keeps the high-capacity Base Station (BS) Decoder frozen in `FP32` while compressing the mobile UE Encoder via `FP16`, `INT8` dynamic quantization, and `50% L1 Pruning + INT8`.

**Live Interactive Dashboard:** [https://6g-quantized-csi-compression.streamlit.app/](https://6g-quantized-csi-compression.streamlit.app/)

---

## Key Highlights
* **3GPP-Compliant Channel Data:** Generated 10,000 Massive MIMO downlink channel realizations (32 BS antennas × 32 subcarriers, 28 GHz carrier frequency, 100 ns delay spread) using **NVIDIA Sionna** (`CDL-A` NLOS urban model) transformed into the sparse angular-delay domain via 2D-FFT.
* **Asymmetric Edge-Cloud Architecture:** Lightweight convolutional + linear UE Encoder paired with a CsiNet-inspired residual refinement BS Decoder.
* **3.9× Edge Memory Reduction:** At `CR = 1/4`, `INT8` quantization shrinks the UE Encoder from **4,123.7 KB → 1,052.4 KB** with only a **0.62 dB** NMSE drop (`-24.39 dB → -23.77 dB`) and **0.413 ms** CPU inference latency.
* **Ultra-Compact Extreme Compression:** At `CR = 1/16`, `INT8` fits the entire mobile UE Encoder into **282.9 KB** (3.7× smaller) while maintaining **-22.91 dB** NMSE.

---

## Benchmark Results (3GPP CDL-A Test Set)

### Compression Ratio = 1/4 (`latent_dim = 512`)
| UE Encoder Variant | Test NMSE (dB) | UE Encoder Size (KB) | Size Reduction | CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | -24.39 | 4,123.7 | 1.0× | 0.474 |
| **FP16** | -24.39 | 2,064.7 | 2.0× | 1.013* |
| **INT8 (Dynamic)** | **-23.77** | **1,052.4** | **3.9×** | **0.413** |
| **50% Pruned + INT8** | -22.23 | 1,052.4† | 3.9× | 0.352 |

### Compression Ratio = 1/16 (`latent_dim = 128`)
| UE Encoder Variant | Test NMSE (dB) | UE Encoder Size (KB) | Size Reduction | CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | -23.43 | 1,050.2 | 1.0× | 0.284 |
| **FP16** | -23.43 | 527.9 | 2.0× | 0.813* |
| **INT8 (Dynamic)** | **-22.91** | **282.9** | **3.7×** | **0.352** |
| **50% Pruned + INT8** | -20.68 | 282.9† | 3.7× | 0.347 |

*\*FP16 CPU latency reflects software emulation on x86 CPUs; mobile NPUs/GPUs execute FP16 natively faster.*  
*†Dense PyTorch state dicts store zeroed weights; sparse storage or gzip compression unlocks additional memory savings.*

---

## Visualizations

### 1. Reconstruction Accuracy Across Quantization Modes
![NMSE Comparison](plots/fig1_nmse_comparison.png)

### 2. Edge-Deployment Pareto Frontier (Size vs. Accuracy)
![Pareto Frontier](plots/fig2_pareto_size_vs_nmse.png)

### 3. 2D Angular-Delay CSI Reconstruction Heatmaps
![CSI Heatmaps](plots/fig3_csi_heatmaps.png)

---

## Repository Structure
```text
6g-quantized-csi-compression/
├── app.py                              # Interactive Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── data/
│   └── X_test_sample.npy               # Sample 3GPP CDL-A test CSI matrices
├── models/
│   ├── baseline_fp32_cr4.pth           # FP32 baseline autoencoder (CR 1/4)
│   ├── baseline_fp32_cr16.pth          # FP32 baseline autoencoder (CR 1/16)
│   ├── encoder_fp16_cr4.pth            # FP16 UE Encoder (CR 1/4)
│   ├── encoder_fp16_cr16.pth           # FP16 UE Encoder (CR 1/16)
│   ├── encoder_int8_cr4.pth            # INT8 UE Encoder (CR 1/4)
│   ├── encoder_int8_cr16.pth           # INT8 UE Encoder (CR 1/16)
│   ├── encoder_pruned50_int8_cr4.pth   # 50% Pruned + INT8 UE Encoder (CR 1/4)
│   ├── encoder_pruned50_int8_cr16.pth  # 50% Pruned + INT8 UE Encoder (CR 1/16)
│   └── benchmark_results.json          # Saved NMSE, size, and latency metrics
└── plots/
    ├── fig1_nmse_comparison.png        # 300 DPI NMSE bar chart
    ├── fig2_pareto_size_vs_nmse.png    # 300 DPI Pareto frontier plot
    └── fig3_csi_heatmaps.png           # 300 DPI 2D CSI heatmaps
