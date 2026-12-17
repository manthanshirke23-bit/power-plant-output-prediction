"""
POWER PLANT OUTPUT PREDICTION SYSTEM
Streamlit app that loads the saved scaler + models and shows MLP and Linear
Regression predictions side by side.

Run from the project root:  streamlit run app.py
"""
import os

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURES = ["Temperature", "Vacuum", "Pressure", "Humidity"]

# Slider ranges match the synthetic dataset (see data/power_plant_data.csv)
SLIDERS = {
    "Temperature": dict(label="🌡️ Ambient Temperature (°C)", min_value=2.0, max_value=37.0, value=20.0, step=0.1),
    "Vacuum": dict(label="🌀 Exhaust Vacuum (cm Hg)", min_value=25.0, max_value=81.0, value=50.0, step=0.1),
    "Pressure": dict(label="🧭 Ambient Pressure (mbar)", min_value=992.0, max_value=1033.0, value=1013.0, step=0.1),
    "Humidity": dict(label="💧 Relative Humidity (%)", min_value=25.0, max_value=100.0, value=70.0, step=0.1),
}

st.set_page_config(page_title="Power Plant Output Prediction", page_icon="⚡", layout="wide")

st.markdown(
    """
    <style>
    .main-title {font-size: 2.3rem; font-weight: 800; letter-spacing: 0.5px; margin-bottom: 0;
                 background: linear-gradient(90deg, #f59e0b, #ef4444); -webkit-background-clip: text;
                 -webkit-text-fill-color: transparent;}
    .subtitle {font-size: 1.1rem; color: #6b7280; margin-top: 0.2rem; margin-bottom: 1.2rem;}
    .card {border-radius: 14px; padding: 1.3rem 1.5rem; color: white; text-align: center;}
    .card h3 {margin: 0 0 0.4rem 0; font-size: 1.1rem; font-weight: 600; color: white;}
    .card .value {font-size: 2.6rem; font-weight: 800; line-height: 1.1;}
    .card .unit {font-size: 1rem; opacity: 0.85;}
    .mlp {background: linear-gradient(135deg, #2563eb, #1e3a8a);}
    .lin {background: linear-gradient(135deg, #f97316, #9a3412);}
    </style>
    """,
    unsafe_allow_html=True,
)


MODEL_FILES = {name: os.path.join(MODEL_DIR, f"{name}.pkl") for name in ["scaler", "mlp_model", "linear_model"]}


@st.cache_resource
def load_artifacts():
    """Load scaler and both models once per server process (not on every slider move)."""
    return {name: joblib.load(path) for name, path in MODEL_FILES.items()}


@st.cache_data
def load_metrics():
    path = os.path.join(MODEL_DIR, "metrics.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, index_col=0)


st.markdown('<p class="main-title">⚡ POWER PLANT OUTPUT PREDICTION SYSTEM</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Based Electrical Power Generation Estimator</p>', unsafe_allow_html=True)

# Check files before calling the cached loader, so a "missing" state is never cached
missing = [os.path.basename(p) for p in MODEL_FILES.values() if not os.path.exists(p)]
if missing:
    st.error(
        f"Model files not found in `models/`: {', '.join(missing)}.\n\n"
        "Run `notebooks/power_plant_prediction.ipynb` top to bottom to train and save the models, "
        "then restart the app."
    )
    st.stop()

try:
    artifacts = load_artifacts()
except Exception as exc:  # noqa: BLE001 - corrupted or incompatible pickle
    st.error(f"Could not load model files: {exc}. Re-run the notebook to regenerate them.")
    st.stop()

scaler, mlp_model, linear_model = artifacts["scaler"], artifacts["mlp_model"], artifacts["linear_model"]

# ---------------- Sidebar inputs ----------------
with st.sidebar:
    st.header("Operating Parameters")
    st.caption("Adjust the four environmental conditions.")
    inputs = {f: st.slider(**cfg) for f, cfg in SLIDERS.items()}
    predict = st.button("⚡ Predict Output", type="primary", width="stretch")

# ---------------- Input summary ----------------
st.subheader("Input Parameter Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Ambient Temperature", f"{inputs['Temperature']:.1f} °C")
c2.metric("Exhaust Vacuum", f"{inputs['Vacuum']:.1f} cm Hg")
c3.metric("Ambient Pressure", f"{inputs['Pressure']:.1f} mbar")
c4.metric("Relative Humidity", f"{inputs['Humidity']:.1f} %")

st.divider()

# ---------------- Prediction ----------------
st.subheader("Predicted Net Electrical Output")
if predict:
    try:
        input_df = pd.DataFrame([inputs], columns=FEATURES)   # same column order as training
        scaled = scaler.transform(input_df)                     # identical preprocessing to training
        mlp_pred = float(mlp_model.predict(scaled)[0])
        lin_pred = float(linear_model.predict(scaled)[0])
        st.session_state["last"] = (mlp_pred, lin_pred)
    except Exception as exc:  # noqa: BLE001 - show any prediction error to the user
        st.error(f"Prediction failed: {exc}")

if "last" in st.session_state:
    mlp_pred, lin_pred = st.session_state["last"]
    left, right = st.columns(2)
    with left:
        st.markdown(
            f'<div class="card mlp"><h3>🧠 Neural Network (MLP Regressor)</h3>'
            f'<div class="value">{mlp_pred:.2f}</div><div class="unit">MW</div></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f'<div class="card lin"><h3>📈 Linear Regression</h3>'
            f'<div class="value">{lin_pred:.2f}</div><div class="unit">MW</div></div>',
            unsafe_allow_html=True,
        )
    diff = mlp_pred - lin_pred
    st.info(f"Difference between models (MLP − Linear): **{diff:+.2f} MW**")
else:
    st.info("Set the parameters in the sidebar and click **⚡ Predict Output**.")

st.divider()

# ---------------- Model comparison ----------------
st.subheader("Model Comparison (test set, 160 unseen records)")
metrics = load_metrics()
if metrics is not None:
    mlp_m, lin_m = metrics.loc["MLP Regressor"], metrics.loc["Linear Regression"]
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**🧠 MLP Regressor**")
        a, b, c = st.columns(3)
        a.metric("R²", f"{mlp_m['R2']:.4f}", f"{mlp_m['R2'] - lin_m['R2']:+.4f}")
        b.metric("RMSE", f"{mlp_m['RMSE']:.2f} MW", f"{mlp_m['RMSE'] - lin_m['RMSE']:+.2f}", delta_color="inverse")
        c.metric("MAE", f"{mlp_m['MAE']:.2f} MW", f"{mlp_m['MAE'] - lin_m['MAE']:+.2f}", delta_color="inverse")
    with m2:
        st.markdown("**📈 Linear Regression**")
        a, b, c = st.columns(3)
        a.metric("R²", f"{lin_m['R2']:.4f}")
        b.metric("RMSE", f"{lin_m['RMSE']:.2f} MW")
        c.metric("MAE", f"{lin_m['MAE']:.2f} MW")
    table = metrics[["MAE", "MSE", "RMSE", "R2"]].rename(
        columns={"MAE": "MAE (MW)", "MSE": "MSE (MW²)", "RMSE": "RMSE (MW)", "R2": "R² Score"}
    )
    st.dataframe(table.style.format("{:.4f}"), width="stretch")
else:
    st.warning("metrics.csv not found – re-run the notebook to regenerate it.")

# ---------------- Explanations ----------------
with st.expander("ℹ️ How the two models work"):
    e1, e2 = st.columns(2)
    with e1:
        net = getattr(mlp_model, "regressor_", mlp_model)
        st.markdown(
            f"""
**Neural Network (MLP Regressor)**
- Hidden layers: `{net.hidden_layer_sizes}` with ReLU activation, trained with Adam.
- Each layer combines the previous layer's outputs, so the network can fit **curved** relationships
  and **interactions** between variables (for example, humidity mattering more on hot days).
- Inputs and target are standardised during training; predictions are returned in MW.
"""
        )
    with e2:
        st.markdown(
            """
**Linear Regression**
- Predicts output as a weighted sum: `b₀ + b₁·T + b₂·V + b₃·P + b₄·H`.
- Fast and easy to interpret, but it can only fit a **flat** surface, so it misses
  the curvature at high temperatures and vacuums.
- Used here as the baseline the neural network has to beat.
"""
        )

st.caption(
    "⚠️ Educational project. Models are trained on a **synthetic** dataset, not real plant measurements, "
    "and are not suitable for operational use."
)
