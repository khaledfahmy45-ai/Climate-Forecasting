import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="1-Step Time Series Forecaster", layout="wide")
st.title("1-Step Ahead Time Series Forecaster (TensorFlow GRU)")

artifacts_dir = Path("artifacts")
scaler_path = artifacts_dir / "scaler.json"
model_path = artifacts_dir / "model.keras"
sample_path = artifacts_dir / "sample_tail.csv"

if not model_path.exists() or not scaler_path.exists():
    st.error("Missing artifacts/model.keras or artifacts/scaler.json. Run Cells 1–11 first.")
    st.stop()

meta = json.loads(scaler_path.read_text())

@st.cache_resource
def get_model():
    return tf.keras.models.load_model(model_path)

model = get_model()

uploaded = st.file_uploader("Upload CSV to test (optional)", type=["csv"])
if uploaded is not None:
    df_app = pd.read_csv(uploaded)
elif sample_path.exists():
    df_app = pd.read_csv(sample_path)
    st.info("Using bundled artifacts/sample_tail.csv")
else:
    st.warning("Upload a CSV file with columns: T (degC), p (mbar), rh (%)")
    st.stop()

features = meta["features"]
lookback = int(meta["lookback"])
mean = np.asarray(meta["mean"], dtype=np.float32)
scale = np.asarray(meta["scale"], dtype=np.float32)

raw = df_app[features].astype(np.float32).to_numpy()
scaled = (raw - mean) / scale

X_app, y_true_raw = [], []
for i in range(len(scaled) - lookback):
    X_app.append(scaled[i : i + lookback])
    y_true_raw.append(raw[i + lookback, 0])

X_app = np.asarray(X_app, dtype=np.float32)
y_pred_raw = model.predict(X_app, verbose=0).reshape(-1) * scale[0] + mean[0]
y_true_raw = np.asarray(y_true_raw, dtype=np.float32)
y_naive_raw = raw[lookback - 1 : -1, 0]

last_window = ((raw[-lookback:] - mean) / scale)[None, :, :]
next_pred = float(model.predict(last_window, verbose=0)[0, 0] * scale[0] + mean[0])

c1, c2, c3 = st.columns(3)
c1.metric("Next 1-Step Forecast", f"{next_pred:.2f} °C")
c2.metric("Model MAE", f"{np.mean(np.abs(y_true_raw - y_pred_raw)):.3f} °C")
c3.metric("Naive Baseline MAE", f"{np.mean(np.abs(y_true_raw - y_naive_raw)):.3f} °C")

results_df = pd.DataFrame({
    "actual": y_true_raw,
    "predicted_1step": y_pred_raw,
    "naive_persistence": y_naive_raw,
})
st.line_chart(results_df)
st.dataframe(results_df.tail(25), use_container_width=True)
