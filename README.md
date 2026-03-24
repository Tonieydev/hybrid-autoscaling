# Hybrid ML-Based Predictive Auto-Scaling System for Cloud Computing Resources

> **Final-Year Project** | University  
> **Author:** Anthony  
> **Datasets:** NASA HTTP Web Server Log (August 1995) + Google Cluster Trace  
> **Stack:** Python · pandas · scikit-learn · TensorFlow/Keras · matplotlib

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Repository Structure](#3-repository-structure)
4. [Datasets](#4-datasets)
5. [Module 1 — Data Preprocessing](#5-module-1--data-preprocessing)
6. [Module 2 — Reactive Auto-Scaler](#6-module-2--reactive-auto-scaler)
7. [Module 3 — ML Predictive Module](#7-module-3--ml-predictive-module)
8. [Simulator Parameters Reference](#8-simulator-parameters-reference)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Key Concepts Explained](#10-key-concepts-explained)
11. [Current Results](#11-current-results)
12. [Roadmap](#12-roadmap)
13. [How to Run](#13-how-to-run)
14. [Dependencies](#14-dependencies)
15. [References](#15-references)

---

## 1. Project Overview

This project builds and evaluates a **hybrid cloud auto-scaling system** that combines three approaches:

| Layer | Approach | Description |
|---|---|---|
| **Baseline** | Reactive Scaling | Responds to demand *after* it is observed — with realistic provisioning delay and cooldown |
| **Layer 2** | Predictive Scaling (ML) | Forecasts future demand using LSTM and scales *ahead of time* |
| **Layer 3** | Hybrid Decision Engine | Combines reactive + predictive with confidence-weighted arbitration |

**Why this matters in real cloud systems:**

Reactive scaling always reacts too late — by the time an alarm fires and a new instance boots, the traffic spike has already violated your SLA. Predictive scaling solves this but requires an accurate forecast. The hybrid engine uses ML predictions when confidence is high and falls back to reactive logic when uncertainty is high.

---

## 2. System Architecture

```
Raw Log Data
     │
     ▼
┌─────────────────────┐
│  Data Preprocessing  │  ← preprocess_nasa.ipynb
│  (aggregation,       │
│   normalization)     │
└────────┬────────────┘
         │ nasa_workload_clean_5min.csv
         │ google_demand_5min_clean.csv
         ▼
┌─────────────────────┐
│  Reactive Scaler     │  ← reactive_autoscaler.ipynb  [DONE]
│  (Instant + Realistic│
│   with delay/cooldown)│
└────────┬────────────┘
         │ results_df (metrics)
         ▼
┌─────────────────────┐
│  ML Predictive       │  ← ml_predictive_module.ipynb  [DONE]
│  Module (RF + LSTM)  │
└────────┬────────────┘
         │ trained LSTM model
         ▼
┌─────────────────────┐
│  Predictive Scaler   │  ← predictive_autoscaler.ipynb  [TODO]
│  (LSTM-driven)       │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Hybrid Engine       │  ← hybrid_engine.ipynb  [TODO]
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Evaluation &        │  ← evaluation.ipynb  [TODO]
│  Comparison          │
└─────────────────────┘
```

---

## 3. Repository Structure

```
hybrid-autoscaling/
│
├── Data/
│   ├── raw/                              # Original log files (not committed — exceeds GitHub limits)
│   └── processed/
│       ├── nasa_workload_clean_5min.csv
│       └── google_demand_5min_clean.csv
│
├── Notebooks/
│   ├── preprocess_nasa.ipynb             # Data cleaning & aggregation [DONE]
│   ├── reactive_autoscaler.ipynb         # Instant + realistic reactive baseline [DONE]
│   ├── ml_predictive_module.ipynb        # RF + LSTM model training & comparison [DONE]
│   ├── predictive_autoscaler.ipynb       # LSTM-driven predictive scaler [TODO]
│   ├── hybrid_engine.ipynb              # Combined decision engine [TODO]
│   └── evaluation.ipynb                 # Cross-system comparison [TODO]
│
├── Figures/
│   ├── reactive_realistic_overview.png   # 3-panel demand/instances/utilization plot
│   ├── reactive_realistic_zoom.png       # Zoom into peak demand region
│   ├── ml_feature_importance.png         # Random Forest feature importance
│   ├── rf_prediction_vs_actual.png       # RF prediction accuracy
│   ├── lstm_prediction_vs_actual.png     # LSTM prediction accuracy
│   └── lstm_training_loss.png            # LSTM training/validation loss curve
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 4. Datasets

### NASA HTTP Web Server Log

| Property | Value |
|---|---|
| File | `Data/processed/nasa_workload_clean_5min.csv` |
| Source | NASA Kennedy Space Center web server, August 1995 |
| Time range | 1995-08-01 → 1995-08-31 |
| Granularity | 5-minute intervals |
| Rows | 8,928 |
| Demand scaling | ×2 (stress-testing under simulated growth scenarios) |

**Columns:**

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | Start of 5-minute window |
| `requests` | float | Total HTTP requests in the window |
| `demand` | float | Normalised load score (0–100 scale, scaled ×2 → 0–200) |

### Google Cluster Trace

| Property | Value |
|---|---|
| File | `Data/processed/google_demand_5min_clean.csv` |
| Source | Google cluster CPU usage trace (2011) |
| Granularity | 5-minute intervals |

**Columns:**

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | Start of 5-minute window |
| `demand` | float | Normalised CPU demand score (0–100 scale) |

---

## 5. Module 1 — Data Preprocessing

**File:** `preprocess_nasa.ipynb`

Takes raw NASA HTTP log data and produces a clean, regularly-spaced time series at 5-minute intervals.

| Step | Logic | Real cloud equivalent |
|---|---|---|
| Load raw logs | Parse timestamps from access log | CloudWatch log ingestion |
| Aggregate to 5-min bins | Group requests by window, count per bin | CloudWatch metric resolution |
| Handle missing intervals | Forward-fill or zero-fill gaps | CloudWatch gap-filling |
| Normalise demand (0–100) | `demand = (requests / max_requests) * 100` | Percentage-of-capacity metric |
| Save to CSV | Export cleaned data | S3 / data lake storage |

---

## 6. Module 2 — Reactive Auto-Scaler

**File:** `reactive_autoscaler.ipynb`

### Two Variants Implemented

**Variant A — Instant Scaling (Baseline):**
Scales instances immediately with no delay. Establishes the theoretical best-case reactive performance.

**Variant B — Realistic Scaling:**
Adds real cloud behavior: provisioning delay (2-step pending queue), cooldown (2 steps), and threshold hysteresis (0.75 up / 0.30 down).

### Realistic Scaling Features

| Feature | Implementation | Real cloud equivalent |
|---|---|---|
| Provisioning delay | `pending_queue` with `step + delay` activation | EC2 instance boot time (~2-5 min) |
| Cooldown | `cooldown_counter` blocks actions for N steps | AWS ASG cooldown period (300s default) |
| Hysteresis | Separate up (0.75) / down (0.30) thresholds | AWS CloudWatch dual-alarm pattern |
| Asymmetric scaling | Scale-up delayed (queue), scale-down instant | EC2 termination (~30s) vs launch (~90-180s) |
| Scaling events log | Every decision recorded with timestamp, action, utilization | CloudWatch Auto Scaling activity history |

---

## 7. Module 3 — ML Predictive Module

**File:** `ml_predictive_module.ipynb`

### Dual-Model Architecture

Two models trained and compared. LSTM selected as the primary model for the predictive autoscaler.

### Feature Engineering

| Feature Type | Features | Purpose |
|---|---|---|
| Lag values | demand at t-1, t-2, t-3, t-4, t-5, t-6, t-12, t-24, t-288 | Recent history + same time yesterday |
| Rolling statistics | 6-step mean, 6-step std, 12-step mean | Trend and volatility |
| Temporal | hour, minute, day_of_week, is_weekend | Daily/weekly patterns |
| Target | demand at t+2 (2 steps ahead = 10 min) | Matches provisioning delay |

### Data Split

Chronological 70/15/15 split (no shuffle — time series):
- Train: 70% (earliest data)
- Validation: 15% (used for early stopping)
- Test: 15% (held out, never seen during training)

### Model Configurations

**Random Forest:**
- 100 trees, max_depth=15, min_samples_split=5
- Used as comparison baseline

**LSTM:**
- 2 LSTM layers (64 → 32 units) with 0.2 dropout
- Dense layers: 16 → 1
- Loss: MSE, Optimizer: Adam
- Early stopping: patience=5, restore_best_weights=True
- Training stopped at epoch 16 (best weights from epoch 11)

### Model Comparison Results

| Metric | RF Train | RF Val | RF Test | LSTM Train | LSTM Val | LSTM Test |
|---|---|---|---|---|---|---|
| MAE | 5.33 | 10.37 | 16.57 | 11.07 | 11.32 | **12.80** |
| RMSE | 7.45 | 13.59 | 24.28 | 15.64 | 14.90 | **17.22** |

**LSTM selected:** Lower test MAE (12.80 vs 16.57), lower RMSE (17.22 vs 24.28), significantly less overfitting (train-test gap of 1.15× vs 3×).

---

## 8. Simulator Parameters Reference

```python
params = {
    "capacity_per_instance": 100,
    "target_utilization": 0.60,
    "provisioning_delay_steps": 2,
    "cooldown_steps": 2,
    "min_instances": 1,
    "max_instances": 20,
    "initial_instances": 1,
    "cost_per_instance_step": 1.0,
    "scale_up_threshold": 0.75,
    "scale_down_threshold": 0.3
}
```

| Parameter | Meaning | Real Cloud Equivalent |
|---|---|---|
| `capacity_per_instance` | Max demand units one instance can handle | EC2 instance vCPU/memory capacity |
| `target_utilization` | Keep utilisation at or below this fraction | AWS Target Tracking policy target |
| `provisioning_delay_steps` | Steps for a new instance to become active | EC2 boot time (~2–5 minutes) |
| `cooldown_steps` | Minimum steps between scaling actions | AWS ASG cooldown period |
| `scale_up_threshold` | Utilization above this triggers scale-up | CloudWatch high CPU alarm |
| `scale_down_threshold` | Utilization below this triggers scale-down | CloudWatch low CPU alarm |
| `min_instances` / `max_instances` | Instance count bounds | ASG min/max capacity |
| `cost_per_instance_step` | Cost per instance per timestep | EC2 per-hour billing |

---

## 9. Evaluation Metrics

| Metric | Formula | Goal | Maps to |
|---|---|---|---|
| **SLA Violation Rate** | `mean(sla_violation)` | Minimise | Hypothesis 1 |
| **Average Utilization** | `mean(utilization)` | Maximise toward target | Hypothesis 2 |
| **Estimated Cost** | `cumulative_cost[-1]` | Minimise | Hypothesis 2 |
| **Scaling Actions** | Count of scale-up + scale-down events | Minimise (stability) | Hypothesis 3 |
| **Prediction MAE** | `mean(\|predicted - actual\|)` | Minimise | Hypothesis 4 |

---

## 10. Key Concepts Explained

### Provisioning Delay
In real cloud systems, a new instance needs 1–5 minutes to boot and pass health checks. The `provisioning_delay_steps` parameter models this — a scale-out triggered now won't help until 2 timesteps (10 minutes) later. This is the core weakness of reactive scaling and the motivation for predictive scaling.

### Cooldown
Rapid scaling decisions (scaling out, then immediately back in) waste cost and destabilise systems. A cooldown period prevents new scale actions until enough time has passed. AWS Auto Scaling enforces this by default (300s).

### Threshold Hysteresis
Using different thresholds for scale-up (0.75) and scale-down (0.30) creates a dead zone that prevents oscillation. Without this, the system would thrash — scaling up at 0.61, down at 0.59, endlessly.

### Demand Scaling (×2)
Demand values are scaled by a factor of 2.0 to simulate growth scenarios. This creates stress conditions where provisioning delay causes real SLA violations, demonstrating the value of predictive scaling. The original temporal patterns are preserved.

### Why LSTM Over Random Forest?
LSTM generalizes better to unseen data (train-test MAE gap of 1.15× vs RF's 3×). RF memorizes training patterns but fails on new workload shapes. For an autoscaler that must make reliable real-time decisions, consistent accuracy matters more than peak training performance.

---

## 11. Current Results

### Reactive Auto-Scaler (×2 demand, NASA dataset)

| Metric | Instant Scaling | Realistic Scaling |
|---|---|---|
| SLA Violation Rate | 0.0000 (0%) | 0.0040 (0.4%) |
| Average Utilization | 0.3617 (36.2%) | 0.3993 (39.9%) |
| Total Cost | 12,522 | 11,572 |
| Scaling Events | N/A | 332 (166 up, 166 down) |
| Max Active Instances | 4 | 3 |

### ML Predictive Module (×2 demand, NASA dataset)

| Model | Test MAE | Test RMSE | Overfitting (train/test MAE ratio) |
|---|---|---|---|
| Random Forest | 16.57 | 24.28 | 3.1× (severe) |
| **LSTM (selected)** | **12.80** | **17.22** | **1.15× (minimal)** |

---

## 12. Roadmap

| # | Module | Notebook | Status |
|---|---|---|---|
| 1 | Data Preprocessing | `preprocess_nasa.ipynb` | ✅ Done |
| 2 | Instant Reactive Baseline | `reactive_autoscaler.ipynb` | ✅ Done |
| 3 | Realistic Reactive (delay/cooldown) | `reactive_autoscaler.ipynb` | ✅ Done |
| 4 | Visualization & Comparison | `reactive_autoscaler.ipynb` | ✅ Done |
| 5 | ML Predictive Module (RF + LSTM) | `ml_predictive_module.ipynb` | ✅ Done |
| 6 | Predictive Autoscaler (LSTM-driven) | `predictive_autoscaler.ipynb` | 🔲 Next |
| 7 | Hybrid Decision Engine | `hybrid_engine.ipynb` | 🔲 Pending |
| 8 | Google Dataset Evaluation | All notebooks | 🔲 Pending |
| 9 | Final Comparison | `evaluation.ipynb` | 🔲 Pending |
| 10 | Report Figures & Tables | All notebooks | 🔲 Pending |

---

## 13. How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Tonieydev/hybrid-autoscaling.git
cd hybrid-autoscaling

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate    # Windows
# source .venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run notebooks in order
jupyter notebook Notebooks/preprocess_nasa.ipynb
jupyter notebook Notebooks/reactive_autoscaler.ipynb
jupyter notebook Notebooks/ml_predictive_module.ipynb
```

> **Note:** Processed datasets are in `Data/processed/`. Raw data files exceed GitHub's 100MB limit and are not committed. Download from original sources if needed (see References).

---

## 14. Dependencies

```
pandas
numpy
matplotlib
scikit-learn
tensorflow
jupyter
```

Install all at once:

```bash
pip install pandas numpy matplotlib scikit-learn tensorflow jupyter
```

---

## 15. References

- NASA Kennedy Space Center HTTP Log Dataset — [ITA archive](http://ita.ee.lbl.gov/html/contrib/NASA-HTTP.html)
- Google Cluster Usage Traces — [Google Research](https://research.google/tools/datasets/google-cluster-workload-traces/)
- AWS Auto Scaling Target Tracking Policies — [AWS Documentation](https://docs.aws.amazon.com/autoscaling/ec2/userguide/as-scaling-target-tracking.html)
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Bhagavathiperumal, S. (2020). Auto Scaling of Cloud Resources using Time Series and Machine Learning Prediction (Master's thesis). University of Technology Sydney.
- Dang-Quang, N. M., & Yoo, M. (2021). Deep Learning-Based Autoscaling Using Bidirectional LSTM for Kubernetes. *Applied Sciences*, 11(9), 3835.

---

*This project is part of a final-year undergraduate computer science dissertation.*
