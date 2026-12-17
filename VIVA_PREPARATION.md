# Viva Preparation – Case Study 113: MLP Regressor for Power Plant Output Prediction

Numbers to remember (test set, 160 records):

| | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 7.49 MW | 8.81 MW | 0.7386 |
| MLP (64, 32) | 2.23 MW | 2.81 MW | 0.9735 |

800 records → 640 train / 160 test. Noise added: σ = 2.5 MW. MLP stopped after 129 epochs. RMSE reduced by 68.2 %.

---

## A. 30 Viva Questions with Answers

**Machine learning basics**

**1. What is Machine Learning?**
Getting a computer to learn a pattern from data instead of being given explicit rules. Here, we never tell the model the output formula; it learns the mapping from 640 examples.

**2. What is supervised learning?**
Learning from labelled data: every input row comes with the correct answer. Our labels are the Power_Output values. The model learns to map inputs to labels and is then tested on rows it hasn't seen.

**3. What is regression? How is it different from classification?**
Regression predicts a continuous number (power in MW). Classification predicts a category (e.g. "fault / no fault"). This is a regression problem.

**4. How does Linear Regression work?**
It fits `y = b₀ + b₁x₁ + b₂x₂ + b₃x₃ + b₄x₄` by choosing the coefficients that minimise the sum of squared errors (ordinary least squares). Geometrically it fits a flat hyperplane.

**5. Why did Linear Regression perform worse here?**
The data has squared terms and an interaction. A flat surface can't bend to follow them, so the errors are systematic, which shows up as the arch shape in the residual plot. R² was 0.7386.

**Neural networks**

**6. What is a neural network / MLP?**
A Multi-Layer Perceptron is a feed-forward network: input layer → hidden layers → output layer, every neuron connected to every neuron in the next layer. Ours is 4 inputs → 64 → 32 → 1 output.

**7. What does a single neuron do?**
It computes a weighted sum of its inputs plus a bias, `z = w·x + b`, then applies an activation function, `a = ReLU(z)`.

**8. What do hidden layers do?**
They learn intermediate features. Layer 1 forms 64 different combinations of the 4 inputs; layer 2 combines those into 32 higher-level features; the output neuron combines those into the prediction. Stacking non-linear layers lets the network fit curved surfaces.

**9. What is ReLU and why use it?**
`ReLU(z) = max(0, z)`. It's cheap to compute, doesn't saturate for positive inputs (so gradients don't vanish), and a sum of many ReLU "hinges" can approximate any smooth curve piece by piece. Without a non-linear activation, the whole network would collapse into one linear model.

**10. What is the Adam optimizer?**
A form of gradient descent. It keeps a running average of past gradients (momentum) and of their squares, and uses them to set an adaptive step size for each weight. It works well with default settings, which is why it's the standard choice.

**11. What is backpropagation?**
The algorithm that computes the gradient of the loss with respect to every weight, by applying the chain rule backwards from the output layer. Adam then uses those gradients to update the weights.

**12. Why (64, 32)? How did you choose it?**
I tried five architectures on a validation split taken from the training data: (16) 0.9624, (32) 0.9712, (64, 32) 0.9729, (128, 64) 0.9717, (64, 32, 16) 0.9724. (64, 32) scored best; bigger or deeper ones added thousands of parameters without improving. The test set was never used for this choice.

**13. How many trainable parameters does (64, 32) have?**
2,433. Layer 1: 4×64 + 64 = 320. Layer 2: 64×32 + 32 = 2,080. Output: 32×1 + 1 = 33. Total 320 + 2,080 + 33 = 2,433.

**14. Why did you use TransformedTargetRegressor?**
The target is about 440 MW, but a new network outputs values near 0. Without scaling y, the optimizer spent most epochs just moving the output bias upward, and small networks didn't converge within 1500 epochs (validation R² was negative). Standardising y fixed that. The wrapper inverts the scaling automatically, so `predict()` still returns MW.

**15. What do max_iter, early_stopping and alpha do?**
`max_iter=1500` is the epoch limit. `early_stopping=True` holds out 15 % of the training data and stops when validation score hasn't improved for 50 epochs (ours stopped at 129). `alpha=0.001` is an L2 penalty that keeps the weights small to reduce overfitting.

**Preprocessing**

**16. What does StandardScaler do?**
For each feature: `z = (x − mean) / std`, giving mean 0 and standard deviation 1. The mean and std come from the training data only.

**17. Why is scaling important for neural networks?**
Pressure is around 1015 while temperature is around 20. Unscaled, the large feature dominates the gradients, so gradient descent zig-zags and converges slowly or badly. Scaling gives every feature equal influence at the start. (Linear Regression via least squares gives the same predictions either way, but we scale both so they get identical inputs.)

**18. Why an 80:20 train-test split with random_state=42?**
80 % gives enough data to learn; 20 % (160 rows) is enough for a reliable error estimate. The fixed random_state makes the split, and therefore the results, reproducible.

**19. What is data leakage and how did you prevent it?**
Leakage is when information from the test set influences training, which makes the scores look better than they really are. I prevented it by fitting the scaler on the training set only, choosing the architecture with a validation split from the training data, and touching the test set only once for the final evaluation.

**Overfitting and underfitting**

**20. What is overfitting?**
The model memorises the training data, noise included, and does badly on new data. Sign: low training error, high test error. We guard against it with early stopping, L2 regularisation and a moderate network size.

**21. What is underfitting?**
The model is too simple to capture the pattern, so it does badly on both training and test data. Linear Regression underfits this dataset because it can't represent the curvature.

**Metrics**

**22. What is MAE?**
Mean Absolute Error: the average of |actual − predicted|. It's in MW and easy to explain: the MLP is off by 2.23 MW on average.

**23. What is MSE?**
Mean Squared Error: the average of the squared errors. Squaring punishes large errors heavily. Its unit is MW², so it's hard to read directly. LR 77.70, MLP 7.88.

**24. What is RMSE?**
The square root of MSE, which brings it back to MW. It penalises large errors more than MAE does. MLP 2.81 MW vs LR 8.81 MW. Since the added noise had σ = 2.5 MW, 2.81 is close to the best any model could do.

**25. What is R²?**
The fraction of the variance in the target that the model explains: `1 − SS_res / SS_tot`. 1 is perfect; 0 means no better than always predicting the mean. MLP explains 97.35 % of the variance, LR 73.86 %.

**Deployment**

**26. What is Joblib and why use it?**
A library for saving and loading Python objects to disk. It's efficient for objects containing NumPy arrays, like trained sklearn models. We save `scaler.pkl`, `mlp_model.pkl` and `linear_model.pkl` so the app never retrains.

**27. What is Streamlit?**
A Python library that turns a script into a web app. Widgets like `st.slider` and `st.button` return values directly, and the script re-runs from the top every time the user interacts.

**28. Why `@st.cache_resource`?**
Because Streamlit re-runs the whole script on every slider move. Without caching, the three pickle files would be loaded again each time. `cache_resource` loads them once per server process and shares them. I also check that the files exist *before* calling the cached function, so a "missing files" state never gets cached.

**29. What does `st.columns(2)` do?**
It splits the page into two side-by-side containers. The left one shows the MLP prediction and the right one shows the Linear Regression prediction, so they can be compared at a glance.

**30. What is a synthetic dataset, and can this model be used in a real plant?**
Synthetic data is generated from a formula instead of being measured. It lets us control the true relationship and verify that the model learns it. The model can't be used in a real plant: it has only seen our formula, not real physics or sensor noise. It would need retraining and validation on real data, such as the UCI Combined Cycle Power Plant dataset.

**Bonus – a question you might get:** *"In your scatter plot, output rises slightly as temperature goes from 2 to 10 °C. Is that realistic?"*
Honest answer: no, in real plants output keeps falling as temperature rises. It's a side effect of my synthetic formula (a linear term plus a squared term centred at 18 °C, which peaks around 10 °C). It doesn't affect the comparison, but with real data that curve would be monotonic.

---

## B. The Project in Simple Words (for your professor)

A power plant produces less electricity on hot days, and the exact amount depends on four weather-related readings: temperature, exhaust vacuum, air pressure and humidity. If we can predict output from those readings, the plant can plan what it promises to the grid and notice when a unit is underperforming.

Real plant data wasn't the point of this exercise, so I generated 800 realistic records in Python with a fixed seed. I deliberately built in some curvature (output drops faster at high temperatures) and an interaction between humidity and temperature, plus random noise of 2.5 MW.

I then trained two models. Linear Regression fits a flat plane through the data; it's the simple baseline. The MLP is a small neural network with two hidden layers of 64 and 32 neurons using ReLU, which lets it bend to follow curves. Before training, I standardised the inputs using statistics from the training set only, so nothing leaks in from the test set. I picked the network size using a validation split carved out of the training data.

On 160 unseen test records, the MLP got R² 0.9735 and RMSE 2.81 MW, while Linear Regression got R² 0.7386 and RMSE 8.81 MW. The linear model's errors form a clear curved pattern because it can't represent the curvature; the MLP's errors look random, and its RMSE is almost at the noise level I added.

Finally I saved the scaler and both models with Joblib and built a Streamlit app. You move four sliders, click Predict, and see both predictions side by side in MW, along with the measured test metrics. Since the data is synthetic, this shows the method works; it isn't a model a real plant could use as-is.

---

## C. 2-Minute Presentation Script

> **[0:00 – Intro]** Good morning. My project is Case Study 113: predicting a power plant's electrical output using an MLP neural network, compared against Linear Regression, and deployed as a Streamlit app.
>
> **[0:15 – Problem]** A plant's output depends on four ambient conditions: temperature, exhaust vacuum, pressure and humidity. Hotter air means less output. Predicting this helps with grid planning and catching underperforming units.
>
> **[0:30 – Data]** I generated 800 synthetic records with a fixed seed. The formula includes curved effects and an interaction between humidity and temperature, plus 2.5 MW of random noise. EDA showed no missing values or duplicates, and temperature has the strongest correlation with output, at −0.87.
>
> **[0:50 – Method]** I split the data 80:20 and fitted a StandardScaler on the training data only to avoid leakage. Scaling matters for neural networks because pressure is about fifty times larger than temperature, which would distort the gradients. I trained Linear Regression as the baseline, and an MLP with hidden layers 64 and 32, ReLU activation and the Adam optimizer, with early stopping. I chose that size by comparing five architectures on a validation set taken from the training data.
>
> **[1:20 – Results]** On the test set, the MLP achieved R² 0.97 and RMSE 2.8 MW. Linear Regression got R² 0.74 and RMSE 8.8 MW. That's a 68 % reduction in error. The residual plot shows why: Linear Regression's errors form a curve, while the MLP's errors are random.
>
> **[1:40 – Demo]** I saved the scaler and models with Joblib. The Streamlit app loads them once with cache_resource; you set four sliders, click Predict, and see both predictions side by side. *(show the app)*
>
> **[1:55 – Close]** One caveat: the data is synthetic, so the next step would be real plant data. Thank you.

---

## D. Code Walkthrough

### Notebook

**Section 2 – Imports and paths**
```python
PROJECT_ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
```
Jupyter starts inside `notebooks/`, so this line steps up to the project root. That way `data/` and `models/` are always written in the right place whether you start Jupyter from the root or from `notebooks/`.

**Section 3 – `generate_power_plant_data()`**
- `rng = np.random.default_rng(seed)`: NumPy's modern random generator with a fixed seed, so the CSV is identical on every run.
- Temperature is uniform from 2 to 37. Vacuum, pressure and humidity are each computed from temperature plus noise, then `np.clip` keeps them within physical ranges.
- The power formula has three kinds of terms: linear (main effects), squared like `(temperature − 18)**2` (curvature) and `(humidity − 70) * (temperature − 18)` (interaction). The last two are what Linear Regression can't model.

**Section 4 – EDA**
`df.info()`, `describe()`, `isnull().sum()`, `duplicated().sum()`, a correlation heatmap, histograms, and scatter plots with a quadratic fit line (`regplot(order=2)`) to make the curvature visible.

**Section 5 – Preprocessing**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learns mean/std from TRAIN only
X_test_scaled  = scaler.transform(X_test)        # reuses those same numbers
```
`fit_transform` vs `transform` is the key leakage point. If asked, say: "fit only on training data."

**Section 6 – Linear Regression**
`evaluate()` returns MAE, MSE, RMSE (`np.sqrt(mse)`) and R² in one dict so both models are scored identically. Coefficients are per one standard deviation because the inputs are scaled. Temperature has the largest effect (−14.1).

**Section 7 – MLP**
- `MLP_PARAMS` holds the shared hyperparameters so every candidate is trained the same way.
- `build_mlp()` wraps `MLPRegressor` in `TransformedTargetRegressor(transformer=StandardScaler())`, which scales y for training and un-scales the predictions.
- A second split, `X_tr_sub / X_val`, is cut from the **training** data only. Each candidate trains on `X_tr_sub` and is scored on `X_val`. `chosen = candidates[tuning["val_R2"].idxmax()]` picks the winner.
- The final model is retrained on the full training set. `mlp_model.regressor_` is the inner fitted MLPRegressor (used for `n_iter_` and `loss_curve_`).

**Section 8 – Comparison**
A comparison table built from the measured metrics; Actual vs Predicted plots (points should hug the diagonal); an MAE/RMSE bar chart; a residual scatter plot and density plot (residual = actual − predicted; we want a flat cloud around 0).

**Section 9 – Saving**
`joblib.dump` for the scaler and both models, plus `metrics.csv` so the app shows real measured numbers rather than hard-coded ones. Then the files are reloaded and `np.allclose` checks that they give exactly the same predictions as the in-memory models.

### app.py

| Part | What it does |
|---|---|
| `BASE_DIR = os.path.dirname(os.path.abspath(__file__))` | Builds paths relative to app.py, so the app finds `models/` from wherever it's launched |
| `SLIDERS` dict | One place for each slider's label, min, max and default. The ranges match the dataset so users can't enter values far outside what the model was trained on |
| `missing = [...]` check | Runs *before* the cached loader. If files are missing it shows `st.error` and `st.stop()`, without caching that failure |
| `@st.cache_resource load_artifacts()` | Loads the three .pkl files once per server process |
| `@st.cache_data load_metrics()` | Caches the metrics table (data, not a model object, so `cache_data`) |
| Sidebar | Four `st.slider`s and the `st.button("⚡ Predict Output")` |
| Prediction block | `pd.DataFrame([inputs], columns=FEATURES)` keeps the same column names and order as training → `scaler.transform` → both models predict on the **same** scaled array |
| `st.session_state["last"]` | Keeps the last prediction on screen when a slider moves afterwards (Streamlit re-runs the script on every interaction) |
| `st.columns(2)` | Left: MLP card; right: Linear Regression card, both in MW |
| Comparison section | Reads `metrics.csv` and shows R², RMSE, MAE with `st.metric`, with deltas showing how much better the MLP is |

**Likely follow-up: "Does the app train anything?"** No. It only loads saved files and calls `predict`. All training happens in the notebook.
