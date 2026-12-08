# Wi-Fi CSI Human Activity Recognition (PyTorch)

Device-free human activity recognition (HAR) across **10 indoor activity classes** using Wi-Fi Channel State Information (CSI) amplitude streams and five neural network architectures (**1D-CNN**, **2D-CNN**, **RNN**, **GRU**, **LSTM**) implemented in PyTorch.

## Overview
Conventional camera- and wearable-based HAR systems introduce privacy concerns and user compliance burdens. This repository provides an end-to-end signal conditioning and deep learning pipeline that classifies human activities from ambient 2.4 GHz Wi-Fi CSI amplitude fluctuations while enforcing subject-disjoint evaluation across indoor Line-of-Sight (LOS) and Non-Line-of-Sight (NLOS) environments.

## Dataset
- **Source:** Kaggle [`geninhu/csi-dataset`](https://www.kaggle.com/datasets/geninhu/csi-dataset), derived from the Wi-Fi CSI HAR dataset by Alsaify et al. (2020)[cite: 1, 2].
- **Hardware & Signal:** Intel 5300 NICs (`1×3` antenna links, 30 OFDM subcarriers per link = **90 CSI subcarrier streams**) sampled at **320 Hz** across 3 indoor environments (LOS and NLOS) and 30 subjects (`S01`–`S30`, 5 scripted multi-action scenarios × 20 trials per subject = 3,000 experimental trials)[cite: 1, 2].
- **Activity Classes (10):**
  - `falling_down_from_sitting_position`
  - `falling_down_from_standing_position`
  - `lying`
  - `pick_a_pen_from_the_ground`
  - `sitting`
  - `sitting_down`
  - `stand_still`
  - `standing up`
  - `turning`
  - `walking`
- **Split Design:** Subject-disjoint and room-balanced **60% / 20% / 20% subject split** (**18 Train / 6 Val / 6 Test**, 6/2/2 subjects per environment) performed before windowing to prevent data leakage[cite: 1, 2]. After pure-activity windowing and training-only transient-class oversampling, this produces **31,722 Train**, **8,899 Val**, and **8,809 Test** windows (**49,430** total).

## Signal Processing & Feature Pipeline
1. **Integrity Check:** Verify finite values and guard against `NaN`/`Inf` packets prior to recursive filtering[cite: 1, 2].
2. **Linear-to-dB Conversion:** Convert raw CSI amplitudes (`20 * log10`) so multiplicative Automatic Gain Control (AGC) and room-scale offsets become additive[cite: 1, 2].
3. **Zero-Phase Low-Pass Filtering:** Apply a 4th-order Butterworth low-pass filter (`25 Hz` cutoff at `320 Hz` via `filtfilt`) along each subject's continuous timeline to suppress high-frequency NIC thermal noise while preserving human motion dynamics[cite: 1, 2].
4. **Pure-Activity Windowing:** Slice **512-packet** (`1.60 s`) windows into `(90, 512)` tensors (`stride = 160` / `0.50 s` for steady activities; `stride = 80` / `0.25 s` for transient actions in training and boundary alignment), keeping only windows with a single uniform activity label[cite: 1, 2].
5. **Dual Mean Removal:** Subtract spatial mean across subcarriers (`axis=0`) to cancel per-packet AGC shifts and temporal mean across time (`axis=1`) to remove static room multipath baselines independently within each window[cite: 1, 2].
6. **Leakage-Free Standardization & Augmentation:** Fit Z-score mean and standard deviation on the **training split only** before transforming Train, Validation, and Test sets, and apply training-only random amplitude scaling (`±5%`) and Gaussian noise (`σ = 0.02`) during training[cite: 1, 2].

## Repository Structure
```text
.
├── README.md
├── .gitignore
└── csi_har_pipeline.ipynb
