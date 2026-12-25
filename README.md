<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# Aura Calibration-Free EMG & IMU Gesture Recognition

An independent engineering solution for the **Kaggle Aura: Calibration-Free EMG Challenge**, targeting 6-class gesture recognition (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) across unseen subjects and wearing sessions without per-wear calibration data, evaluated by **Macro-F1**.

---

## Competition Results & Key Metrics

| Metric Category | Validation / Leaderboard | Notes |
|---|---|---|
| **Public LB** | **0.85257** | Best single submission `58974747` (raw + de-hummed neighborhood fusion + pairwise pinch refinement + 15% median reference) |
| **Private LB** | **0.72736** | True cross-subject generalization score; final rank **80 / 458** |
| **Standalone Single-Window Real-Time Baseline** | **0.67654** | Strictly single-window inference without session statistics (Sub `58916365`); zero-diff verification passed on full window-by-window replay |

---

## Original Technical Architecture

1. **Multi-Branch Signal Representation & Power-Line Interference Suppression (`aura_io.py`, `dehum.py`, `batch_solution.py`, `prepare.py`)**:
   - Uniformly resamples 1.4-second sliding windows to **256 samples (8-channel EMG)** and **64 samples (6-axis IMU)**;
   - Implements a zero-phase 50 Hz / 60 Hz and harmonics notch-filtering branch (`dehum.py`) alongside a cross-electrode median-reference branch (`median_reference.py`);
   - Extracts multi-band (12–27 Hz / 27–45 Hz / 45–82 Hz) Hudgins time-domain statistics, log-Euclidean Riemannian tangent-space covariances (`R`), one-vs-rest regularized Common Spatial Patterns (`CSP`), and IMU acceleration/angular-velocity integral and jerk features.
2. **Distribution-Aligned Kernel Learning & Intra-Recording Mutual-kNN Smoothing (`fit.py`, `local_consensus.py`, `recording_diffusion.py`)**:
   - Uses RBF kernel ridge regression with block-weighted Mahalanobis/Euclidean distances and group-level distribution-shift adaptive sample weights;
   - Constructs a transition diffusion operator from mutual nearest neighbors in sensor feature space within each unlabeled recording to suppress electrode-contact fluctuation noise.
3. **Targeted Calibration of Confusable Pinch/Rest Boundaries (`pinch_focus.py`, `pinch_pairwise.py`)**:
   - Identifies high-margin competing `rest` vs. `pinch` windows and reallocates marginal probabilities using standalone single-window multimodal device-kernel blend predictions.
4. **Strict Single-Window Deployment Verification Loop (`bundle_inference.py`, `dehum_live.py`, `device_blend_live.py`)**:
   - Serializes the trained single-window multimodal kernel model into a session-independent inference bundle and verifies exact offline-evaluation parity via window-by-window test-set replay.

---

## Repository Structure

```text
aura-calibration-free-emg/
├── src/
│   ├── aura_io.py                # Data loading, temporal resampling, and sliding-window construction
│   ├── dehum.py                  # Zero-phase 50/60 Hz power-line and harmonic suppression
│   ├── batch_solution.py         # Multi-band spatial covariance, CSP projection, and group rank normalization
│   ├── prepare.py                # Training and test multi-view feature cache builder
│   ├── fit.py                    # Block-weighted kernel classifier, CSP/Boost fusion, and 7-fold subject-grouped CV
│   ├── median_reference.py       # Cross-electrode median differential reference pipeline
│   ├── noise_reference.py        # Auxiliary noise and activity inference branch
│   ├── local_consensus.py        # Intra-recording mutual-kNN graph smoothing
│   ├── pinch_focus.py            # Probability calibration for confusable rest/pinch windows
│   ├── bundle_inference.py       # Strict single-window real-time inference API
│   └── aura_deep_v1.py           # PyTorch dual-branch 1D CNN baseline
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Preprocess data and generate multi-view features
python src/prepare.py data

# 2. Run recording-grouped 7-fold cross-validation and generate submissions
python src/fit.py validate data --draws 3 --methods base spatial hybrid
python src/fit.py predict data --draws 6

# 3. Add cross-electrode median-reference branch and run window-by-window replay check
python src/median_reference.py data --output outputs/median_ref
```
