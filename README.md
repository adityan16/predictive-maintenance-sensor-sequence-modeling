# Predictive Maintenance & Sensor Sequence Modeling

## What This Project Does

This project builds a deep learning model that listens to a machine's sensor readings
over time and predicts — before a breakdown happens — **whether a machine will fail and
exactly what kind of failure it will be** (e.g., Heat Dissipation, Power Failure, Overstrain).

---

## The Dataset

- **Source:** AI4I 2020 Predictive Maintenance Dataset (UCI)
- **Size:** 10,000 rows, each representing one moment in a machine's life
- **Sensors recorded:** Air temperature, Process temperature, Rotational speed, Torque, Tool wear
- **Target:** 6 failure classes — `No Failure`, `Heat Dissipation Failure`, `Power Failure`,
  `Overstrain Failure`, `Tool Wear Failure`, `Random Failures`

**The core challenge:** Over 96% of rows are `No Failure`. The rarest failure type
(`Random Failures`) appears in only 18 out of 10,000 rows — a 536:1 imbalance.
A naive model that always predicts "No Failure" would score 96% accuracy but be completely
useless in practice. This is the **accuracy trap**.

---

## Why Standard Approaches Fail Here

| Problem | Why It Matters |
|---|---|
| Tabular data has no time order | Machines degrade over time — ignoring order loses critical signals |
| Class imbalance (536:1) | A model trained normally will never learn rare failures |
| Data leakage | If future data "leaks" into training, the model cheats and fails in production |
| Raw SMOTE | Synthesizing fake sensor sequences can create physically impossible patterns |

---

## Our Solution

### 1. Feature Engineering

Raw sensor readings are transformed into richer signals:

- **Rolling statistics** (window = 5 steps): Rolling mean and std per sensor, computed
  within each machine's own run. This captures whether a sensor is trending up, spiking,
  or becoming noisy — all early signs of failure.
- **Lag features:** Values from 1, 2, and 3 timesteps ago, so the model can compare
  "where the sensor is now" vs "where it was recently."
- **Physics-derived features:**
  - `power = torque × rotational speed` — proxy for mechanical load
  - `temp_delta = process temp − air temp` — captures heat buildup
  - `torque_wear = torque × tool wear` — interaction signal for overstrain risk

### 2. Handling the Class Imbalance

Three complementary techniques are combined rather than relying on any single approach:

**a) Machine-level stratified split**
The dataset is split at the *machine run* level, not at the row level. This ensures
sequences from the same machine never appear in both training and validation — a form
of data leakage that is easy to miss with sensor data.

**b) Weighted Random Sampler**
During training, each batch is constructed by sampling minority failure sequences more
frequently. Rare classes (e.g., Random Failures) are seen proportionally more often
without creating fake data.

**c) Focal Loss with class-balanced alpha**
Standard cross-entropy loss treats all errors equally. Focal Loss applies a penalty
multiplier `(1 − p)^γ` that makes the model focus harder on examples it is getting wrong.
Combined with per-class alpha weights derived from the effective number of samples
(Class-Balanced Loss formula), the loss function actively penalises missing rare failures.

> **Why not SMOTE?** SMOTE interpolates between existing samples to create synthetic ones.
> For correlated, physics-constrained sensor sequences, interpolation can produce
> physically impossible readings (e.g., torque values that violate thermodynamic limits).
> Weighted sampling is safer — it reuses real data.

### 3. Preventing Data Leakage

This is one of the most critical — and most commonly violated — requirements in time-series modeling.

**What leakage looks like:** If you compute a rolling average over the full dataset before
splitting, the training set's features will contain information from future (validation/test)
timesteps. The model learns to cheat using future knowledge it would never have in production.

**What we do instead:**
- Split is performed at the raw row level **before** any feature scaling or rolling computation
- The `StandardScaler` is fitted **only** on training rows, then applied to val/test separately
- Rolling features are computed **within each machine's own run**, never crossing machine boundaries
- A **purge gap** is placed between training and validation to prevent overlap from sliding windows

### 4. Model Architecture: 1D-CNN + BiGRU + Temporal Attention

```
Input: (batch_size, sequence_length=20, n_features=26)
        ↓
[1D Convolutional Block]
  Conv1D(filters=64, kernel=3) → BatchNorm → ReLU
  Conv1D(filters=64, kernel=3) → BatchNorm → ReLU
  Dropout(0.3)
  → Captures local patterns: sudden torque spikes, rapid temperature rises
        ↓
[Bidirectional GRU (2 layers, hidden=128)]
  → Reads the sequence forward AND backward
  → Captures long-range degradation trends: gradual tool wear increase over many steps
        ↓
[Temporal Attention]
  → Learns which timesteps in the sequence matter most
  → e.g., the 3 steps just before a failure spike get higher weight
        ↓
[Classifier Head]
  Linear(256 → 128) → LayerNorm → ReLU → Dropout
  Linear(128 → 6 classes) → Softmax
        ↓
Output: Probability distribution over 6 failure types
```

**Why this architecture?**

- **1D-CNN:** Sensor data has strong local structure — a failure often begins as a short spike
  or rapid change over 2–3 timesteps. Convolutions are ideal for detecting these local patterns
  efficiently.
- **Bidirectional GRU:** Unlike a standard RNN, BiGRU reads the sequence in both directions.
  This matters because some failure signatures are only recognisable in hindsight (looking back
  at prior context). GRU is chosen over LSTM because it achieves similar performance with
  fewer parameters, reducing overfitting risk on a small dataset.
- **Temporal Attention:** Not all timesteps in a 20-step window are equally informative.
  Attention learns a soft weighting over timesteps so the classifier focuses on the most
  diagnostically relevant moments.
- **LayerNorm (not BatchNorm) in classifier:** BatchNorm requires batch size > 1 during
  training. LayerNorm normalises per sample, making it robust to small or variable batch sizes.

### 5. Loss Function: Focal Loss

$$\text{FL}(p_t) = -\alpha_t \cdot (1 - p_t)^{\gamma} \cdot \log(p_t)$$

| Parameter | Value | Purpose |
|---|---|---|
| `γ` (gamma) | 3.0 | Higher = stronger focus on hard, minority examples |
| `α` (alpha) | Class-balanced weights | Derived from effective sample counts, not raw counts |
| Label smoothing | 0.1 | Prevents overconfident predictions on training data |

When the model correctly predicts `No Failure` with high confidence, `(1 − p_t)` ≈ 0,
so the loss contribution is near zero. When it misses a rare `Random Failure`, `(1 − p_t)` ≈ 1,
and the loss is amplified — forcing the model to pay attention to minority classes.

---

## Validation Strategy

| Choice | Reason |
|---|---|
| Machine-level split (not random row split) | Prevents sequences from the same machine appearing in train and val |
| Scaler fitted on train only | Prevents future statistics leaking into training |
| Rolling features computed within machine runs | Prevents cross-machine boundary contamination |
| Purge gap between splits | Prevents sliding window overlap between train and val |
| Metric: Macro F1 + Balanced Accuracy | Both equally weight all 6 classes; resistant to the accuracy trap |

---

## Evaluation Metrics

Standard accuracy is **not reported** — it is misleading when one class is 96% of the data.

| Metric | Target | Why |
|---|---|---|
| **Macro F1** | > 0.85 | Averages F1 equally across all 6 classes |
| **Balanced Accuracy** | > 0.85 | Averages recall equally across all 6 classes |
| **Per-class Recall** | Monitored per class | Ensures catastrophic failures are not silently missed |

---

## Repository Structure

```
├── predictive_maintenance.ipynb   # Full pipeline notebook
├── pipeline.py                    # Standalone script version
├── README.md                      # This file
├── data/
│   └── predictive_maintenance.csv
├── best_model.pt                  # Saved best model weights
├── training_history.png           # Loss and F1 curves
└── confusion_matrix.png           # Per-class prediction breakdown
```

---

## Requirements

```
torch>=2.0
scikit-learn
pandas
numpy
matplotlib
seaborn
```

Install with:
```bash
pip install torch scikit-learn pandas numpy matplotlib seaborn
```

---

## Key Design Decisions Summary

| Decision | Choice | Alternative Considered | Reason for Choice |
|---|---|---|---|
| Sequence model | 1D-CNN + BiGRU | Pure LSTM, Transformer | Better performance-to-parameter ratio on small dataset |
| Imbalance handling | Weighted sampler + Focal Loss | SMOTE | SMOTE risks physically implausible sequences |
| Normalisation | LayerNorm in classifier | BatchNorm | BatchNorm fails with batch size = 1 |
| Split strategy | Machine-level stratified | Random row split | Prevents machine-level data leakage |
| Loss function | Focal Loss (γ=3) | Weighted cross-entropy | Focal Loss adapts dynamically per sample difficulty |