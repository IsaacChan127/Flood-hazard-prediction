import pymc as pm
import pandas as pd
import numpy as np
import arviz as az
import pytensor.tensor as pt
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import calibration_curve

os.makedirs("results", exist_ok=True)

# ----------------------
# 1. Load and preprocess data
# ----------------------
df = pd.read_csv("flood_data_preprocessed.csv")
X = df.drop(columns=["HAZARD 1 IN 100"])
y = df["HAZARD 1 IN 100"]
y_encoded = LabelEncoder().fit_transform(y)
n_classes = len(np.unique(y_encoded))

# Use a subset for faster computation
X_small = X.iloc[:500].astype("float32")
y_small = y_encoded[:500]

X_train, X_test, y_train, y_test = train_test_split(
    X_small, y_small, test_size=0.2, stratify=y_small, random_state=42
)

# ----------------------
# 2. Define the Bayesian Neural Network model
# ----------------------
n_features = X_train.shape[1]

with pm.Model() as bnn_model:
    w1 = pm.Normal("w1", mu=0, sigma=0.01, shape=(n_features, 16))
    b1 = pm.Normal("b1", mu=0, sigma=0.01, shape=(16,))

    w2 = pm.Normal("w2", mu=0, sigma=0.01, shape=(16, 8))
    b2 = pm.Normal("b2", mu=0, sigma=0.01, shape=(8,))

    w_out = pm.Normal("w_out", mu=0, sigma=0.01, shape=(8, n_classes))
    b_out = pm.Normal("b_out", mu=0, sigma=0.01, shape=(n_classes,))

    x_input = pm.Data("x_input", X_train)
    y_input = pm.Data("y_input", y_train)

    a1 = pt.maximum(0, pm.math.dot(x_input, w1) + b1)
    a2 = pt.maximum(0, pm.math.dot(a1, w2) + b2)
    logits = pm.math.dot(a2, w_out) + b_out

    y_obs = pm.Categorical("y_obs", logit_p=logits, observed=y_input)

# ----------------------
# 3. Function to Evaluate Metrics
# ----------------------
def evaluate_model(trace, method_name):
    with bnn_model:
        pm.set_data({"x_input": X_test})
        ppc = pm.sample_posterior_predictive(trace, var_names=["y_obs"])
        y_pred = np.apply_along_axis(
            lambda x: np.bincount(x, minlength=n_classes).argmax(), axis=0, arr=ppc["y_obs"]
        )

    y_true = y_test
    y_proba = ppc["y_obs"]  # crude estimate, no ppc["p"] here

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    log_likelihood = az.loo(trace, model=bnn_model).loo
    prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=10)
    ece = np.sum(np.abs(prob_true - prob_pred) * np.histogram(y_pred, bins=10)[0]) / len(y_true)
    rhat = az.rhat(trace).to_array().mean().values

    print(f"\n{method_name} Evaluation:")
    print(f"Accuracy:                         {acc:.4f}")
    print(f"Macro F1 Score:                   {f1:.4f}")
    print(f"Log-Likelihood:                  {log_likelihood:.4f}")
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    print(f"R-hat (Convergence Diagnostic):   {rhat:.4f}")
    return y_pred

# ----------------------
# 4. ADVI Inference
# ----------------------
with bnn_model:
    print("\nFitting with ADVI...")
    approx_vi = pm.fit(
        method="advi",
        n=10000,
        obj_optimizer=pm.adam(learning_rate=1e-5),
        callbacks=[pm.callbacks.CheckParametersConvergence(tolerance=1e-4)]
    )
    trace_vi = approx_vi.sample(draws=1000)
    az.to_netcdf(trace_vi, "results/trace_vi_small.nc")

evaluate_model(trace_vi, "ADVI (Small Dataset)")

# ----------------------
# 5. MCMC Inference
# ----------------------
with bnn_model:
    print("\nSampling with MCMC...")
    trace_mcmc = pm.sample(draws=1000, tune=1000, chains=2, target_accept=0.9, return_inferencedata=True)
    az.to_netcdf(trace_mcmc, "results/trace_mcmc_small.nc")

evaluate_model(trace_mcmc, "MCMC (Small Dataset)")
