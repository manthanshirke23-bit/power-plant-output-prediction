# ⚡ MLP Regressor for Power Plant Output Prediction

**Case Study No. 113** · Module IX – Neural Networks & Model Deployment Basics · CO5

A neural network (Scikit-Learn `MLPRegressor`) and a Linear Regression baseline that predict a power plant's net electrical output (MW) from four ambient conditions, served through a Streamlit app that shows both predictions side by side.

> The dataset is **synthetic** and was generated for teaching. It is not real plant data, and the models are not meant for operational use.

---

## Problem Statement
A power plant wants to estimate net electrical output from four environmental operating parameters: ambient temperature, exhaust vacuum, ambient pressure and relative humidity. Build an MLP regression model, compare it with Linear Regression, and deploy a Streamlit app displaying both predictions.

## Objectives
- Generate ~800 reproducible synthetic operating records
- Scale inputs with `StandardScaler` (fitted on training data only)
- Train an `MLPRegressor` with a justified hidden-layer configuration, and a `LinearRegression` baseline
- Compare both with MAE, MSE, RMSE and R²
- Save the scaler and both models with Joblib
- Build a Streamlit app with four sliders, `st.cache_resource` model loading and `st.columns` side-by-side output

## Technologies Used
Python 3.11+, NumPy, Pandas, Matplotlib, Seaborn, Scikit-Learn (`MLPRegressor`, `LinearRegression`, `StandardScaler`), Joblib, Streamlit, Jupyter Notebook

## Project Structure
```
power-plant-output-prediction/
│
├── data/
│   └── power_plant_data.csv          # 800 synthetic records
│
├── models/
│   ├── scaler.pkl                    # StandardScaler fitted on training data
│   ├── mlp_model.pkl                 # MLP Regressor (64, 32)
│   ├── linear_model.pkl              # Linear Regression baseline
│   └── metrics.csv                   # measured test-set metrics (read by the app)
│
├── notebooks/
│   └── power_plant_prediction.ipynb  # full pipeline: data → EDA → training → evaluation → saving
│
├── app.py                            # Streamlit application
├── requirements.txt
├── README.md
├── report.md                         # short project report
└── VIVA_PREPARATION.md               # viva Q&A, presentation script, code walkthrough
```

## Dataset Description
| Column | Unit | Range | Notes |
|---|---|---|---|
| Temperature | °C | 2 – 37 | Ambient temperature |
| Vacuum | cm Hg | 25 – 81 | Exhaust vacuum; rises with temperature |
| Pressure | mbar | 992 – 1033 | Ambient pressure; falls slightly with temperature |
| Humidity | % | 25 – 100 | Relative humidity; falls with temperature |
| Power_Output | MW | 390 – 462 | Target |

Output is generated from a formula with linear effects, squared terms for temperature and vacuum, a humidity × temperature interaction, and Gaussian noise (σ = 2.5 MW). Seed = 42. No missing values, no duplicates.

## ML Algorithms Used
- **Linear Regression**: weighted sum of the inputs; the baseline.
- **MLP Regressor**: 2 hidden layers (64 → 32 neurons), ReLU, Adam, `learning_rate_init=0.001`, `alpha=0.001`, early stopping. The target is also standardised during training (via `TransformedTargetRegressor`) so the network converges quickly; predictions come back in MW. The architecture was chosen from five candidates using a validation split carved from the training data. The test set was not used for selection.

## Evaluation Metrics (test set, 160 records)
| Model | MAE (MW) | MSE (MW²) | RMSE (MW) | R² |
|---|---|---|---|---|
| Linear Regression | 7.4891 | 77.7020 | 8.8149 | 0.7386 |
| **MLP Regressor (64, 32)** | **2.2251** | **7.8818** | **2.8075** | **0.9735** |

The MLP cuts RMSE by 68.2 %. Its RMSE (2.81 MW) is close to the 2.5 MW noise built into the data, so very little learnable error is left.

## Installation
```bash
# 1. Create a virtual environment (from the project root)
python -m venv venv

# 2. Activate it
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

## How to Train the Models
The trained models are already included in `models/`. To regenerate the dataset and models from scratch:

```bash
# Option A: open and run interactively
jupyter notebook notebooks/power_plant_prediction.ipynb
#   then Kernel → Restart & Run All

# Option B: run the whole notebook from the terminal
jupyter nbconvert --to notebook --execute --inplace notebooks/power_plant_prediction.ipynb
```
Both write `data/power_plant_data.csv` and the four files in `models/`.

## How to Launch the Streamlit App
From the project root:
```bash
streamlit run app.py
```
It opens at http://localhost:8501.

## Expected Application Output
- Title **POWER PLANT OUTPUT PREDICTION SYSTEM** with subtitle *AI-Based Electrical Power Generation Estimator*
- Four sliders in the sidebar and a **⚡ Predict Output** button
- An input summary row
- After clicking Predict, two cards side by side: **Neural Network (MLP Regressor)** on the left and **Linear Regression** on the right, each in MW, plus the difference between them
- A model comparison section showing the measured test metrics
- A clear error message if the model files are missing

Example: Temperature 30 °C, Vacuum 65 cm Hg, Pressure 1013 mbar, Humidity 70 % → MLP **419.82 MW**, Linear **422.50 MW**.

## Conclusion
On data with curved relationships and interactions, the MLP clearly beats Linear Regression (R² 0.9735 vs 0.7386). Linear Regression's residuals show a systematic arch, while the MLP's residuals look like random noise. Feature scaling was essential for the MLP to train properly. The next step would be training on real plant data, such as the UCI Combined Cycle Power Plant dataset.
