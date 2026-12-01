#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 12:30:01 2026

@author: andrew
"""


import os
import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from WASP.wass_approx_dss import wass_approx

# --------------------------------------------------
# Configuration
# --------------------------------------------------

p = 600

PARAM_PATH = "parameters_big_cv.csv"
X_PATH = "X_big_cv.csv"

Y_PATH = "y_big_cv.csv"  # replace with your response file



BETA_PATH = "beta_samples.csv"
SIGMA_PATH = "sigma_samples.csv"
WEIGHTS_PATH = "psis_weights.csv"

OUTPUT_DIR = Path("results_mixture_contam")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Read SLURM job parameters
# --------------------------------------------------

params = pd.read_csv(PARAM_PATH)

job_id = int(sys.argv[1])

if not 1 <= job_id <= len(params):
    raise ValueError(f"Invalid job ID: {job_id}")

row = params.iloc[job_id - 1]

lambda_ = float(row["lambda"])
print(lambda_)
fold_id = int(row["n_folds"])
l = int(row["l"])
print(l)


# --------------------------------------------------
# Load data
# --------------------------------------------------

X = pd.read_csv(X_PATH).to_numpy(dtype=np.float64)

beta_raw = pd.read_csv(BETA_PATH).to_numpy(dtype=np.float64)
sigma_all = pd.read_csv(SIGMA_PATH).to_numpy(dtype=np.float64).ravel()
W = pd.read_csv(WEIGHTS_PATH).to_numpy(dtype=np.float64)
y = pd.read_csv(Y_PATH).to_numpy(dtype=np.float64).ravel()



n, p_actual = X.shape
m = len(sigma_all)

assert p_actual == p, f"Expected p={p}, got {p_actual}"
assert len(y) == n

# Standardise beta samples to (m, p)
if beta_raw.shape == (m, p):
    beta_all = beta_raw
elif beta_raw.shape == (p, m):
    beta_all = beta_raw.T
else:
    raise ValueError(
        f"Unexpected beta shape {beta_raw.shape}; "
        f"expected {(m, p)} or {(p, m)}"
    )

assert W.shape == (n, m), (
    f"Expected weights shape {(n, m)}, got {W.shape}"
)

# --------------------------------------------------
# Construct the leave-one-out fold
# --------------------------------------------------

if not 1 <= fold_id <= n:
    raise ValueError(f"Invalid fold ID: {fold_id}")

i = fold_id - 1

X_minus_i = np.delete(X, i, axis=0)

G = X_minus_i.T @ X_minus_i

# --------------------------------------------------
# Resample weighted posterior samples
# --------------------------------------------------

r_state = np.random.RandomState(123456)

# PSIS weights for the held-out observation
weights = W[i].copy()

if not np.all(np.isfinite(weights)) or np.any(weights < 0):
    raise ValueError("Invalid PSIS weights")

weight_sum = weights.sum()

if weight_sum <= 0:
    raise ValueError("PSIS weights sum to zero")

weights /= weight_sum

# Draw m equally weighted samples with replacement
indices = r_state.choice(
    m,
    size=m,
    replace=True,
    p=weights
)

# Resampled coefficients: (m, p)
beta_loo = beta_all[indices]

# Resampled sigma, using the same indices
sigma_loo = sigma_all[indices]

# wass_approx expects samples as (p, m)
samples = beta_loo

# --------------------------------------------------
# Run estimator
# --------------------------------------------------

# result = wass_approx(
#     l,
#     p,
#     samples,
#     lambda_,
#     r_state,
#     X_minus_i,
#     G
# )

seeds = range(1_000_000, 1_000_200)

from joblib import Parallel, delayed
results = Parallel(n_jobs=-1)(
    delayed(wass_approx)(l,
    p,
    samples,
    lambda_,
    r_state,
    X_minus_i,
    G
)
    for r_state in seeds
)

idx, min_result = min(enumerate(results), key=lambda x: x[1][0])

print(idx)
print(min_result)

wasp_weights = np.asarray(min_result[1]).ravel()
wasp_weights /= wasp_weights.sum()
centres = np.asarray(min_result[2])

import numpy as np
from scipy.spatial.distance import cdist

G = centres @ X[i]  # (L,)
B = beta_raw @ X[i]     # (M,)

C = (
    lambda_ * np.count_nonzero(centres, axis=1)[:, None]
    + (G[:, None] - B[None, :])**2 / n
)

from scipy.optimize import linprog
from scipy.sparse import coo_matrix

L, M = C.shape

# Posterior sample weights
q = weights

# Build marginal constraints
# We omit the final column constraint because it is redundant.
rows = np.concatenate([
    np.repeat(np.arange(L), M),
    L + np.tile(np.arange(M - 1), L)
])

cols = np.concatenate([
    np.arange(L * M),
    np.repeat(np.arange(L), M - 1) * M
    + np.tile(np.arange(M - 1), L)
])

A_eq = coo_matrix(
    (np.ones(len(rows)), (rows, cols)),
    shape=(L + M - 1, L * M)
).tocsr()

b_eq = np.concatenate([wasp_weights, q[:-1]])

# Exact empirical Wasserstein optimisation
result = linprog(
    C.ravel(),
    A_eq=A_eq,
    b_eq=b_eq,
    bounds=(0, None),
    method="highs"
)

if not result.success:
    raise RuntimeError(result.message)

# Optimal coupling
pi = result.x.reshape(L, M)

# Wasserstein-2 squared
wasserstein_squared = result.fun

# Original objective
sparsity_penalty = lambda_ * np.dot(
    wasp_weights,
    np.count_nonzero(centres, axis=1)
)

objective_held_out = sparsity_penalty + wasserstein_squared

from scipy.special import logsumexp


# Original PSIS weights for this observation
psis_weights = W[i].copy()
psis_weights /= psis_weights.sum()

# Log weights
log_psis = np.log(psis_weights)
log_wasp = np.log(wasp_weights)

# Mask ALL original posterior coefficient samples
# Shape: (m, l, p)
beta_masked = (
    beta_all[:, None, :]
    * centres[None, :, :]
)

# Predictive means: (m, l)
mu = np.einsum("p,mlp->ml", X[i], beta_masked)

# Gaussian log likelihoods
log_lik = (
    -0.5 * np.log(2 * np.pi)
    - np.log(sigma_all[:, None])
    - 0.5 * (
        (y[i] - mu) / sigma_all[:, None]
    )**2
)

# Integrate over PSIS-weighted posterior samples
log_predictive_models = logsumexp(
    log_lik + log_psis[:, None],
    axis=0
)

# Integrate over WASP centres
log_predictive = logsumexp(
    log_predictive_models + log_wasp
)


print("Pointwise elpd:", log_predictive)
print("Model-specific log predictive densities:", log_predictive_models)


# --------------------------------------------------
# OLS benchmark using WASP-selected predictors
# --------------------------------------------------

centres = np.asarray(min_result[2])

y_minus_i = np.delete(y, i)

squared_errors = np.zeros(l)
predictions = np.zeros(l)
beta_ols = []

for ell in range(l):

    # Identify selected columns
    selected = centres[ell].astype(bool)

    # Restrict training and test design matrices
    X_train = X_minus_i[:, selected]
    X_test = X[i, selected]

    # Fit OLS using training data only
    beta_hat, _, _, _ = np.linalg.lstsq(
        X_train,
        y_minus_i,
        rcond=None
    )

    # Predict held-out observation
    y_pred = X_test @ beta_hat

    # Store results
    predictions[ell] = y_pred
    squared_errors[ell] = (y[i] - y_pred)**2
    beta_ols.append(beta_hat)

# Select the best-performing centre
best_ell = np.argmin(squared_errors)

best_prediction = predictions[best_ell]
best_squared_error = squared_errors[best_ell]
best_beta = beta_ols[best_ell]

print("\nOLS benchmark")
print("------------------------------")
print("Best centre:", best_ell)
print("Selected predictors:", int(centres[best_ell].sum()))
print("Observed y:", y[i])
print("Predicted y:", best_prediction)
print("Squared error:", best_squared_error)

# Compare all centres
ols_comparison = pd.DataFrame({
    "centre": np.arange(l),
    "n_variables": centres.sum(axis=1).astype(int),
    "prediction": predictions,
    "squared_error": squared_errors,
    "difference_from_best": squared_errors - best_squared_error
})

print(ols_comparison.sort_values("squared_error"))



# --------------------------------------------------
# Save results
# --------------------------------------------------

# Objective value from every restart, not only the winner
objectives = np.array([r[0] for r in results], dtype=np.float64)

selected = centres.astype(bool)
assert np.array_equal(selected, centres), "centres are not binary"

# OLS coefficients as (l, p), zero where a variable was not selected
ols_beta = np.zeros((l, p))
for ell in range(l):
    ols_beta[ell, selected[ell]] = beta_ols[ell]

# Benchmarks that do not use y[i] to choose a centre
top_ell = int(np.argmax(wasp_weights))
weighted_prediction = wasp_weights @ predictions

data = dict(
    # identifiers and settings
    job_id=job_id,
    fold_id=fold_id,
    lambda_=lambda_,
    l=l,
    n=n,
    p=p,
    m=m,
    resample_seed=123456,  # must match the RandomState seed used above
    best_seed=seeds[idx],
    # scalar results
    objective=min_result[0],
    elpd=log_predictive,
    y_obs=y[i],
    sq_err_oracle=best_squared_error,  # centre chosen using y[i]
    sq_err_top_weight=squared_errors[top_ell],
    sq_err_weighted=(y[i] - weighted_prediction) ** 2,
    objective_held_out = objective_held_out,
    sparsity_penalty = sparsity_penalty,
    wasserstein_squared = wasserstein_squared,
    # arrays
    seeds=np.asarray(seeds),
    objectives=objectives,
    centres=selected,
    wasp_weights=wasp_weights,
    log_predictive_models=log_predictive_models,
    ols_predictions=predictions,
    ols_beta=ols_beta,
    ols_comparison = np.array(ols_comparison)
)

output_path = OUTPUT_DIR / f"job_{job_id:09d}.npz"
temporary_path = output_path.with_suffix(".tmp")

# Passing a file object stops NumPy appending ".npz" to the temporary name
with open(temporary_path, "wb") as f:
    np.savez_compressed(f, **data)

os.replace(temporary_path, output_path)

print(f"Completed job {job_id}: {output_path}")
