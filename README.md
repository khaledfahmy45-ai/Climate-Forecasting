Epsilon AI, https://epsilonaiglobal.com
# 1-Step Ahead Time Series Forecaster (TensorFlow GRU + Streamlit)

An end-to-end deep learning capstone project that trains a **GRU (Gated Recurrent Unit)** model in TensorFlow on hourly Jena Climate observations (`T (degC)`, `p (mbar)`, `rh (%)`), benchmarks it against a naive persistence baseline (`y_{t-1}`), and serves live 1-step forecasts via **Streamlit Community Cloud**.

## Live Demo
- App URL: `https://<your-username>-<repo-name>.streamlit.app` *(replace after deployment)*

## Project Structure
```text
jena-gru-forecaster/
├── app.py
├── requirements.txt
└── artifacts/
    ├── model.keras
    ├── scaler.json
    └── sample_tail.csv
Methodology Summary
Data & Sampling: Jena Climate dataset subsampled from 10-minute to hourly intervals (last 15,000 rows).

Chronological Split: 70% train / 15% validation / 15% test (no random shuffling to prevent temporal leakage).

Leak-Free Scaling: StandardScaler fit strictly on the training slice; mean and scale saved to artifacts/scaler.json.

Model Architecture: Input(shape=(24, 3)) → GRU(32) → Dense(1), compiled with Adam (1e-3), MSE loss, MAE metric, and EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True).

Baseline Comparison: Evaluated against a 1-step naive persistence baseline (y_hat_t = y_{t-1}).

Results (Latest Run)
Best Checkpoint: Epoch 12 (val_loss: 0.0116, val_mae: 0.0771)

Test Metrics (scaled): MSE 0.0072, MAE 0.0615 (update with your final °C MAE from Cell 11)

Limitations & Disclaimer
Educational capstone demo only; not intended for safety-critical or operational weather decisions.

1-step forecasting is sensitive to input column names, missing values, and distribution shifts outside the training range.
