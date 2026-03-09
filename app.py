import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import json
import os
import datetime

st.set_page_config(page_title="Renewable Energy Forecasting Using AI", layout="centered")

# ------------------------
# Load Model
# ------------------------
def load_model_bundle(path):
    obj = joblib.load(path)
    # Support both: raw model or {"model": model, "meta": meta}
    if isinstance(obj, dict) and "model" in obj:
        model = obj["model"]
        meta = obj.get("meta", {})
    else:
        model = obj
        meta = {}
        # Try to load meta.json if available
        meta_path = os.path.join(os.path.dirname(path), "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
    return model, meta

# ------------------------
# Feature Engineering
# ------------------------
def make_time_features(df, datetime_col):
    dt = pd.to_datetime(df[datetime_col])
    df = df.copy()
    df['year'] = dt.dt.year
    df['month'] = dt.dt.month
    df['day'] = dt.dt.day
    df['hour'] = dt.dt.hour
    df['dayofweek'] = dt.dt.dayofweek
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

    # Cyclical encoding
    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
    df['month_sin'] = np.sin(2*np.pi*(df['month']-1)/12)
    df['month_cos'] = np.cos(2*np.pi*(df['month']-1)/12)
    return df

default_features = [
    'temperature','solar_radiation','wind_speed','humidity',
    'year','month','day','hour','dayofweek','is_weekend',
    'hour_sin','hour_cos','month_sin','month_cos'
]

# ------------------------
# Streamlit UI
# ------------------------
st.title("🔋 Renewable Energy Forecasting Using AI")
st.write("Predict renewable energy output using a trained Random Forest model.")

# Model Loading
model_path = st.text_input("Path to trained model (.joblib)", "artifacts/rf_model.joblib")
if st.button("Load Model"):
    try:
        model, meta = load_model_bundle(model_path)
        st.session_state["model"] = model
        st.session_state["meta"] = meta
        st.success("✅ Model loaded successfully!")
        if meta.get("performance"):
            st.write("📊 Model Performance (from training):", meta["performance"])
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")

# ------------------------
# If model is loaded
# ------------------------
if "model" in st.session_state:
    model = st.session_state["model"]

    # Batch Prediction
    st.divider()
    st.subheader("📂 Batch Prediction from CSV")
    uploaded = st.file_uploader("Upload CSV with at least: datetime, temperature, solar_radiation, wind_speed, humidity", type=["csv"])
    if uploaded and st.button("Run Batch Prediction"):
        try:
            df = pd.read_csv(uploaded)
            dt_candidates = [c for c in df.columns if c.lower() in ("datetime","timestamp","date","time")]
            if not dt_candidates:
                st.error("Missing datetime column.")
            else:
                dt_col = dt_candidates[0]
                df = make_time_features(df, dt_col)
                missing = [c for c in default_features if c not in df.columns]
                if missing:
                    st.error(f"Missing required features: {missing}")
                else:
                    X = df[default_features].values
                    preds = model.predict(X)
                    out = df.copy()
                    out['predicted_power'] = preds
                    st.write(out[[dt_col,'temperature','solar_radiation','wind_speed','humidity','predicted_power']].head(20))

                    csv = out.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download predictions.csv", data=csv, file_name="predictions.csv", mime="text/csv")

                    if 'power_generated' in out.columns:
                        fig, ax = plt.subplots()
                        ax.plot(out['power_generated'][:200], label="Actual")
                        ax.plot(out['predicted_power'][:200], label="Predicted")
                        ax.set_title("Actual vs Predicted (first 200 rows)")
                        ax.set_xlabel("Index")
                        ax.set_ylabel("Power")
                        ax.legend()
                        st.pyplot(fig)
        except Exception as e:
            st.exception(e)

    # Single Prediction
    st.divider()
    st.subheader("🎛️ Single Prediction")

    # Date and time selection
    date = st.date_input("Date")
    time = st.time_input("Time")
    dt = datetime.datetime.combine(date, time)

    temperature = st.number_input("🌡️ Temperature (°C)", -20.0, 60.0, value=25.0, step=0.1)
    solar_radiation = st.number_input("☀️ Solar Radiation (W/m²)", 0.0, 1500.0, value=600.0, step=1.0)
    wind_speed = st.number_input("💨 Wind Speed (m/s)", 0.0, 50.0, value=3.5, step=0.1)
    humidity = st.number_input("💧 Humidity (%)", 0.0, 100.0, value=50.0, step=0.1)

    if st.button("🔮 Predict Single Row"):
        try:
            tmp = pd.DataFrame({
                "datetime": [pd.to_datetime(dt)],
                "temperature": [temperature],
                "solar_radiation": [solar_radiation],
                "wind_speed": [wind_speed],
                "humidity": [humidity]
            })
            tmp = make_time_features(tmp, "datetime")
            X = tmp[default_features].values
            pred = model.predict(X)[0]
            st.success(f"🔮 Predicted Energy Output at {dt}: **{pred:.2f} kW**")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

else:
    st.info("ℹ️ Load a model to begin.")
