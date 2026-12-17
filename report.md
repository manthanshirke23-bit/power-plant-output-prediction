# Project Report: MLP Regressor for Power Plant Output Prediction
**Case Study 113 · Module IX – Neural Networks & Model Deployment Basics · CO5**

**1. Introduction.** A thermal power plant's output changes with the weather. Predicting it from ambient conditions helps with grid scheduling and with spotting underperforming units. This project compares a neural network with a linear baseline on that task and deploys both in a Streamlit app.

**2. Problem Statement.** Estimate net electrical output (MW) from ambient temperature, exhaust vacuum, ambient pressure and relative humidity using Scikit-Learn's `MLPRegressor`, compare it with `LinearRegression`, and show both predictions side by side in a Streamlit application.

**3. Dataset.** 800 records generated in Python with seed 42. **This is a synthetic educational dataset, not real power plant measurements.** Ranges: temperature 2–37 °C, vacuum 25–81 cm Hg, pressure 992–1033 mbar, humidity 25–100 %. Vacuum, pressure and humidity are generated as functions of temperature plus noise, as happens with real weather. Output (390–462 MW) is computed from linear terms, squared terms in temperature and vacuum, a humidity × temperature interaction, and Gaussian noise with σ = 2.5 MW. The data has no missing values and no duplicates.

**4. Methodology.** 80:20 train–test split (`random_state=42`, 640/160 rows). `StandardScaler` fitted on the training set only, then applied to both sets. Linear Regression was trained on the scaled data. For the MLP, five architectures were compared on a 15 % validation split taken from the training data, and the best one was retrained on the full training set. Both models were evaluated once on the test set. The scaler and models were saved with Joblib, and the Streamlit app loads them with `st.cache_resource`.

**5. Linear Regression vs MLP.** Linear Regression predicts a weighted sum of the inputs, so it can only fit a flat surface. An MLP passes the inputs through layers of neurons with a non-linear activation (ReLU). Each layer builds new combinations of the previous one's outputs, so the network can fit curves and interactions. Because the data contains squared terms and an interaction, Linear Regression misses part of the pattern however much data it gets.

**6. Hidden Layer Selection.** Validation R² for the five candidates: (16) 0.9624, (32) 0.9712, **(64, 32) 0.9729**, (128, 64) 0.9717, (64, 32, 16) 0.9724. We chose (64, 32): it scored highest, and larger or deeper networks added thousands of parameters without improving the score. Other settings: ReLU, Adam, learning rate 0.001, L2 penalty α = 0.001, early stopping with patience 50 (training stopped after 129 epochs). The target was standardised during training through `TransformedTargetRegressor`, because without it the network wasted most of its epochs shifting its output from 0 up to around 440 MW.

**7. Importance of Feature Scaling.** The raw inputs differ widely in size: pressure is around 1015 while temperature is around 20. In an MLP, large inputs produce large gradients, and gradient descent then oscillates and converges slowly. Standardising every feature to mean 0 and standard deviation 1 puts them on an equal footing. Fitting the scaler only on training data prevents test-set leakage, and saving it ensures the app transforms inputs exactly as during training.

**8. Evaluation Results (test set, 160 records).**

| Model | MAE (MW) | MSE (MW²) | RMSE (MW) | R² |
|---|---|---|---|---|
| Linear Regression | 7.4891 | 77.7020 | 8.8149 | 0.7386 |
| MLP Regressor (64, 32) | 2.2251 | 7.8818 | 2.8075 | 0.9735 |

The MLP reduced RMSE by 68.2 %. Linear Regression's residuals form an arch: it over-predicts at both ends of the output range and under-predicts in the middle. The MLP's residuals scatter evenly around zero, and its RMSE is close to the 2.5 MW noise floor.

**9. Conclusion.** The MLP Regressor clearly outperformed Linear Regression because the relationship between conditions and output is non-linear. Scaling the inputs (and, here, the target) was necessary for the network to train well. Since the data is synthetic, these results demonstrate the method only. The model is not ready for a real plant. Future work: train on real data such as the UCI Combined Cycle Power Plant dataset, use k-fold cross-validation, and compare with tree-based ensembles.
