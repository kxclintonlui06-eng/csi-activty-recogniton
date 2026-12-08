# Wi-Fi CSI Human Activity Recognition (PyTorch)

Device-free human activity recognition (HAR) across **10 indoor activity classes** using Wi-Fi Channel State Information (CSI) amplitude streams and six deep learning architectures (**MLP**, **1D-CNN**, **2D-CNN**, **RNN**, **GRU**, **LSTM**) implemented in PyTorch.

## Overview
Conventional camera- and wearable-based HAR systems raise privacy and user-compliance challenges. This project builds an end-to-end signal conditioning and deep learning pipeline that classifies human motion from ambient 2.4 GHz Wi-Fi CSI fluctuations while enforcing subject-disjoint evaluation across indoor Line-of-Sight (LOS) and Non-Line-of-Sight (NLOS) environments.

## Dataset
- **Source:** Kaggle [`geninhu/csi-dataset`](https://www.kaggle.com/datasets/geninhu/csi-dataset), derived from the Wi-Fi CSI HAR dataset by Alsaify et al. (2020).
- **Signal Setup:** Intel 5300 NICs (`1×3` antenna links, 30 OFDM subcarriers per link = **90 CSI subcarrier streams**) sampled at **320 Hz** across 3 indoor environments and 30 subjects (5 multi-action scenarios × 20 trials per subject).
- **Activity Classes (10):** `falling_down_from_sitting_position`, `falling_down_from_standing_position`, `lying`, `pick_a_pen_from_the_ground`, `sitting`, `sitting_down`, `stand_still`, `standing up`, `turning`, and `walking`.
- **Evaluation Split:** Subject-disjoint and environment-balanced **60% / 20% / 20% subject split** (**18 Train / 6 Val / 6 Test**; 6 / 2 / 2 subjects per environment) performed prior to windowing to prevent data leakage.

## Signal Processing & Feature Pipeline
1. **Integrity Check:** Verify finite values and sanitize any `NaN`/`Inf` packets prior to recursive filtering.
2. **Linear-to-dB Conversion:** Transform raw CSI amplitudes (`20 * log10`) so multiplicative Automatic Gain Control (AGC) and room-scale offsets become additive.
3. **Zero-Phase Low-Pass Filtering:** Apply a 4th-order Butterworth filter (`25 Hz` cutoff at `320 Hz`, `filtfilt`) along each subject's continuous timeline to suppress high-frequency NIC thermal noise while preserving human motion dynamics.
4. **Pure-Activity Windowing:** Slice **512-packet** (`1.60 s`) windows into `(90, 512)` tensors (`stride = 160` / `0.50 s` for steady actions; `stride = 80` / `0.25 s` for brief transient classes in training and boundary alignment), discarding windows that straddle activity transitions.
5. **Dual Mean Removal:** Subtract spatial mean per packet (`axis=0`) to cancel packet-level AGC jumps and temporal mean per subcarrier (`axis=1`) to remove static room multipath baselines independently within each window.
6. **Leakage-Free Standardization & Augmentation:** Fit Z-score mean and standard deviation on the **training split only** before transforming Train, Validation, and Test sets, and apply training-only random amplitude scaling (`±5%`) and Gaussian noise (`σ = 0.02`).

## Repository Structure
```text
.
├── README.md
├── .gitignore
└── csi_har_pipeline.ipynb
