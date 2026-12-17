# ⚡ Power Plant Output Prediction

### Machine Learning-Based Electrical Power Generation Prediction

<p align="center">

  **🚀 LIVE STREAMLIT APPLICATION**

  [🌐 OPEN POWER PLANT PREDICTION APP](https://power-plant-output-prediction-8c6v9hpmogxwn6w8qvjkkuj.streamlit.app/)

  **📂 GITHUB REPOSITORY**

  [View Source Code on GitHub](https://github.com/manthanshirke23-bit/power-plant-output-prediction)

</p>

---

## 📌 Project Overview

The **Power Plant Output Prediction System** is a Machine Learning project designed to predict electrical power generation based on environmental operating conditions.

The project uses an Artificial Neural Network-based **MLP Regressor** and compares its performance with **Linear Regression**.

An interactive Streamlit dashboard allows users to enter operating parameters and receive real-time power output predictions.

## 🎯 Objectives

- Predict electrical power output using Machine Learning.
- Understand the relationship between environmental conditions and power generation.
- Implement an MLP Regressor model.
- Compare MLP Regressor with Linear Regression.
- Apply feature scaling to improve model performance.
- Deploy the trained models using Streamlit.

## 🧠 Machine Learning Algorithms

**1. MLP Regressor (Multi-Layer Perceptron)**

A neural network-based regression algorithm capable of learning complex, non-linear relationships between input features and power output.

**2. Linear Regression**

A supervised learning algorithm used as a baseline model to predict continuous numerical values.

## 📊 Dataset Information

The project uses a synthetic power plant operating dataset containing approximately 800 records.

### Input Features

| Feature | Description |
|---|---|
| Ambient Temperature | Environmental temperature (°C) |
| Exhaust Vacuum | Exhaust vacuum (cm Hg) |
| Ambient Pressure | Atmospheric pressure (mbar) |
| Relative Humidity | Environmental humidity (%) |

**Target Variable:** Electrical Power Output (MW)

## ⚙️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## ✨ Application Features

- Interactive input sliders for four operating parameters.
- Real-time power output prediction.
- MLP Regressor prediction.
- Linear Regression prediction.
- Model performance comparison.
- Evaluation using R², RMSE and MAE.
- Interactive web-based dashboard.

## 📈 Model Evaluation

Both models are evaluated using:

- **R² Score:** Measures how well the model explains variations in the target variable.
- **RMSE:** Measures the average prediction error, penalizing larger errors.
- **MAE:** Measures the average absolute prediction error.

The application displays the model comparison using the test dataset.

## 📁 Project Structure

```text
power-plant-output-prediction/
│
├── app.py
├── README.md
├── requirements.txt
├── report.md
├── VIVA_PREPARATION.md
│
├── data/
│   └── power_plant_data.csv
│
├── models/
│   ├── mlp_model.pkl
│   ├── linear_model.pkl
│   ├── scaler.pkl
│   └── metrics.csv
│
└── notebooks/
    └── power_plant_prediction.ipynb
```

## 💻 Installation and Local Execution

**Step 1: Clone the repository**

```bash
git clone https://github.com/manthanshirke23-bit/power-plant-output-prediction.git
```

**Step 2: Navigate to the project directory**

```bash
cd power-plant-output-prediction
```

**Step 3: Create a virtual environment**

```bash
python3 -m venv venv
```

**Step 4: Activate the environment**

Mac/Linux:

```bash
source venv/bin/activate
```

**Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 6: Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your browser at:

`http://localhost:8501`

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the GitHub repository.

🌐 **Live Application:**

https://power-plant-output-prediction-8c6v9hpmogxwn6w8qvjkkuj.streamlit.app/

## 👨‍💻 Project Information

**Project Title:** Power Plant Output Prediction

**Domain:** Machine Learning

**Model Type:** Supervised Learning – Regression

**Deployment Platform:** Streamlit Community Cloud

**Programming Language:** Python

---

⭐ If you find this project useful, consider giving the repository a star!

**Developed as a Machine Learning academic project.**
