#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 10 11:19:47 2026

@author: andrew
"""

#### CHOOSING LAMBDA IN A CORSS VALIDATED WAY
#### FIRST GIVEN DATA RUN MCMC TO GET SAMPLES
#### FOR LOOCV WE NEED TO GET THE LOOCV POSTERIOR
#### FOR EACH MISSING X_{-i},Y_{-i} PAIR CALCULATE
#### THE POINTWISE LOG LIKELIHOOD \ell_i
#### THEN THE WEIGHT IS is r_i = exp(-\ell_i)
#### SELF NORMALISE THEN CREATE \hat{\Pi} = \sum_{i=1}^Sw_{i}^(s)\delta_{\beta^{(s)}}
#### OUR CODE ONLY ACCEPTS EQUALLY WEIGHTED SO SAMPLE FROM THAT
#### THUS WE WILL HAVE A GRID OF LAMBDAS AND FOLDS (n of them)
#### FOR EACH COLUMN (the folds) WE HAVE A DIFFERENT POSTERIOR SAMPLE
#### FIT FOR L = 1 AND VARYING LAMBDA DOWN THE COLUMNS
#### CALCULATE PREDICTIVE SCORE (we need options for this).

import os
import sys

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az

from scipy.stats import wasserstein_distance_nd

from bvs import BVS_MCMC
from WASP.wass_approx_dss import wass_approx
from utils.utils import (
    _make_beta,
    _scale_beta,
    basic,
    block_corr,
    decoy,
    AR_1,
    basic_error,
    t_error,
    laplace_error,
    gen_Y
)

from figures.plots import elbow, centre_tables, voronoi_summary, plot_sample_heatmap

from arviz_stats.base import array_stats
from scipy.special import logsumexp
from rehline._base import ReHLine_solver
from sklearn.linear_model import lars_path

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

n = 200          # fixed
K = 2

# --- Ratios (edit these) -------------------------------------
ratio_n_p = .75   # n / p            -> p = n / ratio_n_p
ratio_k_n = 0.55  # active_p / n     -> active_p = ratio_k_n * n
# -------------------------------------------------------------

p = int(round(n / ratio_n_p))
active_p = int(round(ratio_k_n * n))

job_id = 1
seed = 123456

print(f"n={n}, p={p}, active_p={active_p}, K={K}, "
      f"ratio_n_p={ratio_n_p}, ratio_k_n={ratio_k_n}")


def experiment_11(n, p, active_p, seed, n_test=1000):
    '''
    Mixture with K = 2 and equal coefficients.
    overlap_frac controls the proportion of active variables
    shared between consecutive mixture components.
    Normal errors.
    Block correlation in X.

    Returns a training set (X, y), the true coefficients (beta, K x p),
    the training component labels (partition), the training errors,
    and an independent test set (X_test, y_test) from the same DGP.
    The test set is centred/scaled using TRAINING statistics only.
    '''

    K = 2

    # ---------------------------------------------------------
    # True coefficients, shape (K, p).
    # Scaled using the TRAINING n so the SNR is defined once
    # and the same beta is used for train and test.
    # ---------------------------------------------------------
    beta = _make_beta(p, active_p, K)
    beta = _scale_beta(beta, n, SNR=3.5 * np.ones(K))

    block_size = active_p * np.ones(K).astype(int)

    # ---------------------------------------------------------
    # Training data
    # ---------------------------------------------------------
    X = block_corr(n, p, block_size=block_size, rho=0.8, seed=seed)

    # Centre and scale X; KEEP these statistics for the test set
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0, ddof=1)
    X = (X - X_mean) / X_std

    epsilon = basic_error(n, seed=seed)
    y, partition = gen_Y(X, beta, epsilon, seed=seed)

    # Centre y (no intercept in the fitted model); KEEP the mean
    y_mean = y.mean(axis=0)
    #y = y - y_mean

    # ---------------------------------------------------------
    # Test data: same DGP, same beta, but independent draws.
    # Every random call gets its own seed offset so nothing is a
    # copy of the training data (block_corr, basic_error and gen_Y
    # all default to seed=123456 otherwise).
    # ---------------------------------------------------------
    X_test = block_corr(n_test, p, block_size=block_size, rho=0.8,
                        seed=seed + 10_00)
    X_test = (X_test - X_mean) / X_std          # training mean/std, not test's own

    epsilon_test = basic_error(n_test, seed=seed + 20_00)
    y_test, partition_test = gen_Y(X_test, beta, epsilon_test,
                                   seed=seed + 30_00)
    #y_test = np.asarray(y_test).ravel() - y_mean  # training mean of y

    # ---------------------------------------------------------
    # Sanity checks (cheap, and they catch the shape/seed bugs)
    # ---------------------------------------------------------
    assert X_test.shape == (n_test, p), X_test.shape
    assert epsilon_test.shape[0] == n_test, epsilon_test.shape
    assert y_test.shape == (n_test,), y_test.shape
    assert not np.allclose(X_test[:5, :5], X[:5, :5]), "test X looks like a copy of train X"

    return X, y, beta, partition, epsilon, X_test, y_test, partition_test, epsilon_test

X,y,beta,partition,epsilon,X_test,y_test,partition_test, epsilon_test = experiment_11(n,p,active_p,seed)


def primal_obj_batch(X_train, z_train, Gamma, lam):
    """
    Primal objective  lam * 1'gamma + (1/m) ||X_train gamma - z_train||^2  for every row of Gamma.

    Gamma : (K, p) array, one binary model per row
    lam   : scalar      -> returns (K,)
            array (L,)  -> returns (K, L); column l uses lam[l]
    """
    m = X_train.shape[0]
    R = Gamma @ X_train.T - z_train            # (K, m): row k is the residual of model k
    rss = np.einsum("km,km->k", R, R) / m      # (K,), lambda-free
    size = Gamma.sum(axis=1)                   # (K,)
    if np.ndim(lam) == 0:
        return lam * size + rss
    return np.outer(size, lam) + rss[:, None]


# def experiment_9(n, p, active_p, overlap_frac, seed, n_test=1000):
#     '''
#     Mixture with K = 2 and equal coefficients.
#     overlap_frac controls the proportion of active variables
#     shared between consecutive mixture components.
#     Normal errors.
#     Block correlation in X.

#     Returns a training set (X, y), the true coefficients (beta, K x p),
#     the training component labels (partition), the training errors,
#     and an independent test set (X_test, y_test) from the same DGP.
#     The test set is centred/scaled using TRAINING statistics only.
#     '''

#     # ---------------------------------------------------------
#     # True coefficients, shape (K, p).
#     # Scaled using the TRAINING n so the SNR is defined once
#     # and the same beta is used for train and test.
#     # ---------------------------------------------------------
#     beta = _make_beta(p, active_p)
#     beta = _scale_beta(beta, n, SNR=3.5 * np.ones(K))

#     block_size = active_p * np.ones(K).astype(int)

#     # ---------------------------------------------------------
#     # Training data
#     # ---------------------------------------------------------
#     X = basic(n, p, seed=seed)

#     # Centre and scale X; KEEP these statistics for the test set
#     X_mean = X.mean(axis=0)
#     X_std = X.std(axis=0, ddof=1)
#     X = (X - X_mean) / X_std

#     epsilon = basic_error(n, seed=seed)
#     y, partition = gen_Y(X, beta, epsilon, seed=seed)

#     # Centre y (no intercept in the fitted model); KEEP the mean
#     y_mean = y.mean(axis=0)
#     #   y = y - y_mean

#     # ---------------------------------------------------------
#     # Test data: same DGP, same beta, but independent draws.
#     # Every random call gets its own seed offset so nothing is a
#     # copy of the training data (block_corr, basic_error and gen_Y
#     # all default to seed=123456 otherwise).
#     # ---------------------------------------------------------
#     X_test = basic(n, p,seed=seed + 10_00)
#     X_test = (X_test - X_mean) / X_std          # training mean/std, not test's own

#     epsilon_test = basic_error(n_test, seed=seed + 20_00)
#     y_test, partition_test = gen_Y(X_test, beta, epsilon_test,
#                                    seed=seed + 30_00)
#     #y_test = np.asarray(y_test).ravel() - y_mean  # training mean of y

#     # ---------------------------------------------------------
#     # Sanity checks (cheap, and they catch the shape/seed bugs)
#     # ---------------------------------------------------------
#     assert X_test.shape == (n_test, p), X_test.shape
#     assert epsilon_test.shape[0] == n_test, epsilon_test.shape
#     assert y_test.shape == (n_test,), y_test.shape
#     assert not np.allclose(X_test[:5, :5], X[:5, :5]), "test X looks like a copy of train X"

#     return X, y, beta, partition, epsilon, X_test, y_test, partition_test, epsilon_test

# X,y,beta,partition,epsilon,X_test,y_test,partition_test, epsilon_test = experiment_9(n,p,active_p,0.5,seed)


labels, counts = np.unique(partition, return_counts=True)
pi = counts / len(partition)

labels, counts = np.unique(partition_test, return_counts=True)
pi_test = counts / len(partition_test)

# y  = y.reshape(-1,1)
# # Set up and run
# g_scale = (1.5**2)*np.log(p)

D_star = int(round(1.5 * active_p))

# numpy matrices of draws
with pm.Model() as m:
    sigma = pm.HalfNormal("sigma", 2.5)
    tau = pm.HalfStudentT("tau", nu=5,
                          sigma=D_star / (p - D_star) * sigma / np.sqrt(n))
    lam = pm.HalfStudentT("lam", nu=5, sigma=.1, shape=p)
    c2 = pm.InverseGamma("c2", 1, 1)
    lam_t = lam * pt.sqrt(c2 / (c2 + tau**2 * lam**2))
    z = pm.Normal("z", 0, 1, shape=p)
    beta_hs = pm.Deterministic("beta_hs", z * tau * lam_t)
    pm.Normal("obs", pt.dot(X, beta_hs), sigma, observed=y)
    idata = pm.sample(target_accept=0.95, random_seed=seed,max_treedepth=8,chains=1,cores=8)

plot_sample_heatmap(idata.posterior['beta_hs'][:,:,:50])
input()
# p x M matrix of posterior draws (columns are draws)
samples = idata.posterior["beta_hs"].values.reshape(-1, p)   # (p, M)

# Calculate pointwise likelihood at every posterior draw
idata = pm.compute_log_likelihood(
    idata,
    model=m,
    var_names=["obs"]
)

# Posterior coefficient draws
beta_samples = idata.posterior["beta_hs"].values

C, D, p = beta_samples.shape
M = C * D

beta_samples = beta_samples.reshape(M, p)

# Pointwise log-likelihood
log_lik = idata.log_likelihood["obs"].values

assert log_lik.shape == (C, D, n)

print(beta_samples.shape)  # (M, p)
print(log_lik.shape)       # (C, D, n)


log_weights, pareto_k = array_stats.psislw(
    -log_lik,
    axis=(0, 1),
    r_eff=1.0
)

log_weights = log_weights.reshape(n, M)

# Normalise each observation's weights
log_weights -= logsumexp(
    log_weights, axis=1, keepdims=True
)

W = np.exp(log_weights)

assert W.shape == (n, M)
assert np.allclose(W.sum(axis=1), 1.0)

beta_loo = W @ beta_samples

assert beta_loo.shape == (n, p)

Z_loo = np.empty((n, n - 1))

indices = np.arange(n)

for i in range(n):
    keep = indices != i
    Z_loo[i] = X[keep] @ beta_loo[i]
    
y_pred_loo = np.sum(X * beta_loo, axis=1)

lambdas = np.linspace(0.01,.5,num=50)

cutoff = 1e-4
tol_fix = 1e-9     # guards against fixing on rounding error


fix0 = np.zeros((n, len(lambdas), p), dtype=bool)   # gamma_j = 0 in every optimum
fix1 = np.zeros((n, len(lambdas), p), dtype=bool)   # gamma_j = 1 in every optimum
gap = np.zeros((n, len(lambdas)))                   # UB - LB, for diagnostics


import time

from scipy.stats import norm

# ---------------- primal step settings ----------------
enum_max = 21        # |F| <= enum_max: exact enumeration (2^16 = 65,536 models, milliseconds)
miqp_max = 60       # enum_max < |F| <= miqp_max: exact MIQP; above: best LARS model
miqp_time = 60.0     # seconds per MIQP; on timeout keep the best point found and record the bound


def free_qp(X_train, z_train, lam, fix0_ik, fix1_ik):
    """Reduced objective on the free set: gF' QF gF + cF' gF + const."""
    m = X_train.shape[0]
    F = np.flatnonzero(~(fix0_ik | fix1_ik))
    O = np.flatnonzero(fix1_ik)
    z_O = z_train - X_train[:, O].sum(axis=1)
    XF = X_train[:, F]
    QF = XF.T @ XF / m
    cF = lam - 2.0 * (XF.T @ z_O) / m
    const = lam * O.size + (z_O @ z_O) / m
    return F, O, QF, cF, const


def solve_free_enum(QF, cF, chunk=1 << 16):
    """Exact minimum of gF' QF gF + cF' gF over {0,1}^f by enumeration in chunks."""
    f = cF.size
    if f == 0:
        return np.zeros(0), 0.0
    shifts = np.arange(f)
    best_val, best_idx = np.inf, 0
    for start in range(0, 1 << f, chunk):
        idx = np.arange(start, min(start + chunk, 1 << f))
        B = ((idx[:, None] >> shifts) & 1).astype(float)          # (chunk, f), one model per row
        vals = np.einsum("bf,bf->b", B @ QF, B) + B @ cF
        j = int(np.argmin(vals))
        if vals[j] < best_val:
            best_val, best_idx = vals[j], idx[j]
    return ((best_idx >> shifts) & 1).astype(float), best_val

from pyscipopt import Model, quicksum

miqp_max = 80        # start lower than with Gurobi; raise it after checking t_solve
miqp_time = 120.0    # seconds per MIQP


def psd_factor(QF):
    """Return R with R' R = QF. Upper-triangular Cholesky; eigen fallback if QF is singular."""
    QF = 0.5 * (QF + QF.T)
    try:
        return np.linalg.cholesky(QF).T
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(QF)
        return np.sqrt(np.clip(w, 0.0, None))[:, None] * V.T


def solve_free_scip(QF, cF, g_start, time_limit):
    """
    Exact min of gF' QF gF + cF' gF over {0,1}^f with SCIP.
    Returns (gF, optimal?, lower bound without const).
    """
    f = cF.size
    R = psd_factor(QF)
    lo = np.minimum(R, 0.0).sum(axis=1) - 1e-9          # bounds on w_k = R[k] @ g for binary g
    hi = np.maximum(R, 0.0).sum(axis=1) + 1e-9

    mdl = Model()
    mdl.hideOutput()
    mdl.setParam("limits/time", float(time_limit))     # limits/gap is 0 by default: solve to optimality

    g = [mdl.addVar(vtype="B", name=f"g{j}") for j in range(f)]
    w = [mdl.addVar(lb=float(lo[k]), ub=float(hi[k]), name=f"w{k}") for k in range(f)]
    t = mdl.addVar(lb=0.0, ub=float(np.sum(np.maximum(lo ** 2, hi ** 2))), name="t")

    for k in range(f):
        nz = np.flatnonzero(R[k])
        mdl.addCons(quicksum(float(R[k, j]) * g[j] for j in nz) - w[k] == 0)
    mdl.addCons(quicksum(wk * wk for wk in w) <= t)
    mdl.setObjective(t + quicksum(float(cF[j]) * g[j] for j in range(f)), "minimize")

    # warm start from the incumbent: SCIP prunes against its objective from the first node
    w0 = R @ g_start
    sol = mdl.createSol()
    for j in range(f):
        mdl.setSolVal(sol, g[j], float(g_start[j]))
    for k in range(f):
        mdl.setSolVal(sol, w[k], float(w0[k]))
    mdl.setSolVal(sol, t, float(w0 @ w0))
    mdl.trySol(sol, printreason=False)

    mdl.optimize()

    if mdl.getNSols() > 0:
        best = mdl.getBestSol()
        gF = np.round([mdl.getSolVal(best, v) for v in g]).astype(float)
    else:
        gF = g_start.copy()
    return gF, mdl.getStatus() == "optimal", mdl.getDualbound()




# ---------------- storage ----------------
L = len(lambdas)
y_vec = np.ravel(y)
sigma_draws = idata.posterior["sigma"].values.reshape(M)   # same (chain, draw) order as beta_samples

gamma_hat_all = np.zeros((n, L, p), dtype=bool)
method = np.full((n, L), "", dtype="<U4")    # 'enum', 'miqp' or 'lars'
exact = np.zeros((n, L), dtype=bool)          # gamma_hat is a certified optimum
obj_hat = np.zeros((n, L))                    # primal objective of gamma_hat
bnd_gap = np.zeros((n, L))                    # (obj_hat - best lower bound) / lam, 0 if exact
t_solve = np.zeros((n, L))
size_hat = np.zeros((n, L), dtype=int)

y_hat = np.zeros((n, L))                      # held-out prediction of the summary
sq_err = np.zeros((n, L))                     # (y_i - y_hat)^2
abs_err = np.zeros((n, L))                    # |y_i - y_hat|
lpd = np.zeros((n, L))                        # log sum_s W_is N(y_i | y_hat, sigma_s^2)
dss_err = np.zeros((n, L))                    # (y_pred_loo_i - y_hat)^2: distance to the gamma = 1 prediction



U = np.ones((1, p))
for i in range(n):
    
    keep = indices != i

    X_train = X[keep] * beta_loo[i] 
    m, p = X_train.shape
    z_train = Z_loo[i]

    # Centre of the quadratic term
    a = 2 * z_train / m 
    
    # ReHLine feature matrix: (p, m)
    X_reh = np.sqrt(2 / m) * X_train.T
    
    # Binary incumbent from the basic cutoff (fixed across lambda)
    # then compute its primal objective so we can use it for screening rule
    gamma_inc = (np.abs(beta_loo[i]) > cutoff).astype(float)
    r_inc = X_train @ gamma_inc - z_train
    rss_inc = (r_inc @ r_inc) / m

    Lambda_ws = None
    
    # ---- every binary model on the LARS path, scored for all lambdas at once ----
    _, _, path = lars_path(X_train, z_train, method="lasso", max_iter=1000,
                           Gram=X_train.T @ X_train)                      # Gram optional, faster since m > p
    Gamma = np.vstack([path.T > 0, path.T != 0]).astype(float)           # (K, p), one model per row
    Gamma = np.unique(Gamma, axis=0)                                      # drop repeated supports
    obj = primal_obj_batch(X_train, z_train, Gamma, np.asarray(lambdas))

    for k, lam in enumerate(lambdas):

        V = (X_train.T @ a - lam).reshape(1, p)

        if Lambda_ws is None:
            res = ReHLine_solver(X_reh, U, V,max_iter=5000,tol=1e-6)
        else:
            res = ReHLine_solver(
                X_reh, U, V,max_iter=5000,tol=1e-6,
                Lambda=Lambda_ws
            )

        Lambda_ws = res.Lambda
        
        dual_u = res.beta
        u_hat = a + np.sqrt(2 / m) * dual_u
        
        # ---------------- one-step screen ----------------
        kb = int(np.argmin(obj[:, k]))         # best row (model) for this lambda
        UB = obj[kb, k]                        # = obj[:, k].min()
        gamma_inc = Gamma[kb]                 # incumbent objective
        s = X_train.T @ u_hat - lam
        LB = z_train @ u_hat - 0.25 * m * (u_hat @ u_hat) - np.maximum(s, 0).sum() #dual objective
        thresh = UB + tol_fix * max(1.0, abs(UB))

        fix0[i, k] = LB + np.maximum(-s, 0) > thresh          # forcing gamma_j = 1 exceeds UB
        fix1[i, k] = LB + np.maximum(s, 0) > thresh           # forcing gamma_j = 0 exceeds UB
        gap[i, k] = UB - LB
        # ---------------- primal step on the free set ----------------
        t0 = time.perf_counter()
        F, O, QF, cF, const = free_qp(X_train, z_train, lam, fix0[i, k], fix1[i, k])
        gamma_hat = gamma_inc.copy()              # fixings never contradict the incumbent
        lower = LB                                # best lower bound on P* so far
        
        if F.size <= enum_max:
            gF, _ = solve_free_enum(QF, cF)
            gamma_hat[F] = gF
            method[i, k], exact[i, k] = "enum", True
        # elif F.size <= miqp_max:
        #     gF, opt, bound = solve_free_scip(QF, cF, gamma_inc[F], miqp_time)
        #     gamma_hat[F] = gF
        #     method[i, k], exact[i, k] = "miqp", opt
        #     lower = max(lower, const + bound)

        else:
            method[i, k] = "lars"                 # best LARS model, no certificate
        
        obj_hat[i, k] = primal_obj_batch(X_train, z_train, gamma_hat[None, :], lam)[0]
        if exact[i, k]:
            assert obj_hat[i, k] <= thresh, (i, k, obj_hat[i, k], UB)   # exact solve cannot lose to the incumbent
        if obj_hat[i, k] > UB:                    # e.g. timed-out MIQP, or rounding
            gamma_hat, obj_hat[i, k] = gamma_inc.copy(), UB
        if exact[i, k]:
            lower = obj_hat[i, k]
        bnd_gap[i, k] = max(obj_hat[i, k] - lower, 0.0) / lam
        t_solve[i, k] = time.perf_counter() - t0
        
        # ---------------- predictive scores for held-out observation i ----------------
        gamma_hat_all[i, k] = gamma_hat > 0.5
        size_hat[i, k] = int(gamma_hat.sum())
        y_hat[i, k] = X[i] @ (beta_loo[i] * gamma_hat)
        e_i = y_vec[i] - y_hat[i, k]
        sq_err[i, k] = e_i ** 2
        abs_err[i, k] = abs(e_i)
        lpd[i, k] = logsumexp(log_weights[i] + norm.logpdf(y_vec[i], y_hat[i, k], sigma_draws))
        dss_err[i, k] = (y_pred_loo[i] - y_hat[i, k]) ** 2



lam_arr = np.asarray(lambdas)

# gamma = 1 baseline (LOO posterior mean), same plug-in form as the summaries
lpd_full = np.array([logsumexp(log_weights[i] + norm.logpdf(y_vec[i], y_pred_loo[i], sigma_draws))
                     for i in range(n)])
mse_full = np.mean((y_vec - y_pred_loo) ** 2)

se = lambda a: a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
elpd_diff = lpd - lpd_full[:, None]           # paired, per fold

summary = pd.DataFrame({
    "lambda": lam_arr,
    "size_mean": size_hat.mean(0),
    "mse": sq_err.mean(0),
    "mse_se": se(sq_err),
    "mae": abs_err.mean(0),
    "elpd": lpd.sum(0),
    "elpd_diff_vs_full": elpd_diff.sum(0),
    "elpd_diff_se": np.sqrt(n) * elpd_diff.std(0, ddof=1),
    "dss_mse": dss_err.mean(0),
    "frac_enum": (method == "enum").mean(0),
    "frac_miqp": (method == "miqp").mean(0),
    "frac_lars": (method == "lars").mean(0),
    "frac_exact": exact.mean(0),
    "bnd_gap_over_lam_max": bnd_gap.max(0),
    "time_s": t_solve.sum(0),
})
print(summary.to_string(index=False))
print(f"gamma = 1 baseline: mse {mse_full:.4g}, elpd {lpd_full.sum():.1f}")

k_min = int(np.argmin(summary["mse"].values))
ok = summary["mse"].values <= summary["mse"].values[k_min] + summary["mse_se"].values[k_min]
k_1se = int(np.flatnonzero(ok)[np.argmax(lam_arr[ok])])     # sparsest lambda within 1 SE
k_elpd = int(np.argmax(summary["elpd"].values))
print(f"min MSE at lambda={lam_arr[k_min]:.4g}, 1-SE at lambda={lam_arr[k_1se]:.4g}, "
      f"max elpd at lambda={lam_arr[k_elpd]:.4g}")



p_full = fix0.shape[2]
n_fix0 = fix0.sum(axis=2)
n_fix1 = fix1.sum(axis=2)              # (n, L): fixed to 1
n_free = p_full - n_fix0 - n_fix1

        

# from scipy.special import expit

# # beta has shape (M, p)
# beta_mean = samples.mean(axis=0)

# # Absolute posterior mean coefficients
# magnitude = np.abs(beta_mean)

# # Sigmoid parameters
# a = 20
# c = 0.2

# # Screening scores
# scores = expit(a * (magnitude - c))

# # Screen variables
# keep = scores >= 0.05

# beta_reduced = samples[:, keep]



#### CREATE FOLDS (the folds are just all n held out once) #######


#### CREATE MATRIX OF SAMPLES FOR EACH FOLD ########
#### TAKE SAMPLES, FOR EACH SAMPLE CALCULATE THE LOG LIKELIHOOD FOR HELD OUT DATA
#### RAW WEIGHT IS NEGATIVE EXP OF THAT
#### SELF NORMALISE
#### np.choice WITH WEIGHTS FROM SELF NORMALISED (I THINK HERE WE SHOULD DOUBLE THE NUMBER OF SAMPLES)
#### TO BE CLEAR I WILL NOT STORE A TENSOR OF SAMPELS LIKE THAT I WILL JUST NP.CHOICE ON WEIGHTS TO GET 
#### INDICIES OF WHICH ONES ARE BEING USED AND CAN BE SAMPLED MULTIPLE TIMES  LIKE I WANT A GRID OF [[]...[]] OF SHAPE NXM
#### AND EACH M SAMPLE INSIDE IS INDICIES BETWEEN 0 AND M-1
#### (SINCE WE SELF NORMALISE AND RE SAMPLE I THINK THIS MAY GET RID OF WEIGHT DECAY/HUGE WEIGHT PROBLEMS OF IMPORTANT VARIABLES)

#### RUN METHOD ON EACH COLUMN AND LAMBDA #######

#### CALCULATE PREDICTIVE SCORE #########

# import itertools
# Ls = [1,2,4,8,16,32]
# seeds = list(range(1,22))

# combined = list(itertools.product(Ls, seeds))
# from joblib import Parallel, delayed

# G = X.T@X

# # X_reduced = X[:, keep]

# # # Calculate Gram matrix
# # G_reduced = X_reduced.T @ X_reduced
# results = Parallel(n_jobs=-1)(
#     delayed(wass_approx)(c[0],p,samples,20.5,c[1],X,G)
#     for c in combined
# )

# # results = []
# # for c in combined:
# #     results.append(wass_approx(c[0],p,samples,1.0,c[1]))



# min_per_class = {}
# for key, group in itertools.groupby(results, key=lambda x: (x[-2])):
#     min_per_class[key] = min(group, key=lambda x: x[0])

# elbow(min_per_class,'elbow')

# for L in Ls:
#     df,latex = centre_tables(min_per_class,L)
#     with open("latex_table_"+str(L)+".txt", "w") as f:
#         f.write(latex)
#     voronoi_summary(min_per_class, samples, 'voronoi_'+str(L),L=L,threshold=0.2)