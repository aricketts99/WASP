#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 22:06:24 2026

@author: andrew
"""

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

from figures.plots import elbow, centre_tables, voronoi_summary

from arviz_stats.base import array_stats
from scipy.special import logsumexp
from rehline._base import ReHLine_solver
from sklearn.linear_model import lars_path

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

n = 1000          # fixed
K = 2

# --- Ratios (edit these) -------------------------------------
ratio_n_p = 1.75   # n / p            -> p = n / ratio_n_p
ratio_k_n = 0.05  # active_p / n     -> active_p = ratio_k_n * n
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
    beta = _scale_beta(beta, n, SNR=1.5 * np.ones(K))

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
    tau = pm.HalfStudentT("tau", nu=2,
                          sigma=D_star / (p - D_star) * sigma / np.sqrt(n))
    lam = pm.HalfStudentT("lam", nu=5, sigma=1, shape=p)
    c2 = pm.InverseGamma("c2", 1, 1)
    lam_t = lam * pt.sqrt(c2 / (c2 + tau**2 * lam**2))
    z = pm.Normal("z", 0, 1, shape=p)
    beta_hs = pm.Deterministic("beta_hs", z * tau * lam_t)
    pm.Normal("obs", pt.dot(X, beta_hs), sigma, observed=y)
    idata = pm.sample(target_accept=0.95, random_seed=seed,max_treedepth=8,chains=8,cores=8)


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



# ============================================================
# CROSS-VALIDATION OVER LAMBDA: screen + primal step + scores
# Incumbent: threshold sweep of the relaxed (dual) solution.
# LARS kept alongside for an objective and timing comparison.
# ============================================================
import time
import warnings
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from scipy.stats import norm, spearmanr
from sklearn.exceptions import ConvergenceWarning
import matplotlib.pyplot as plt

# ---------------- settings ----------------
lambdas = np.linspace(0.2, 0.5, num=100)
lam_arr = np.asarray(lambdas, dtype=float)
tol_fix = 1e-9               # guards against fixing on rounding error
enum_max = 16                # |F| <= enum_max: exact by enumeration; otherwise keep the incumbent
incumbent_source = "sweep"   # "sweep", "lars", or "best" (better of the two at each fold and lambda)
lars_iter = 1000             # as in the original LARS incumbent
n_jobs = 1                   # 1 = plain loop (easy to debug); e.g. 8 once a small run works
folds = np.arange(n)         # quick test: np.sort(np.random.default_rng(seed).choice(n, 100, replace=False))

assert incumbent_source in ("sweep", "lars", "best")
y_vec = np.ravel(y)
sigma_draws = idata.posterior["sigma"].values.reshape(M)   # same (chain, draw) order as beta_samples
XtX = X.T @ X                                              # once; each fold uses a rank-one downdate

# PSIS weights must be indexed by observation: row i of log_weights should track -log_lik[:, :, i]
rank_corr = spearmanr(log_weights[0], -log_lik.reshape(M, n)[:, 0]).correlation
assert rank_corr > 0.9, f"log_weights rows do not line up with observations (rank corr {rank_corr:.2f})"


def primal_gram(G, m, lam, gamma):
    """lam * 1'gamma + (1/m)||X_train gamma - z_train||^2, using G = X_train'X_train and z_train = X_train 1."""
    d = gamma - 1.0
    return lam * gamma.sum() + d @ G @ d / m


def sweep_incumbent(G, m, lam, gamma_box, s):
    """
    Threshold sweep of the relaxed solution: best of the p + 1 nested models order[:k], k = 0..p
    (all zeros to all ones). Order: gamma_box descending, ties broken by the dual vote s. O(p^2).
    """
    p = G.shape[0]
    order = np.lexsort((-s, -np.round(gamma_box, 6)))
    Gp = G[np.ix_(order, order)]
    step = 2.0 * np.triu(Gp).sum(axis=1) - np.diag(Gp)     # m * RSS decrease when order[k] is added
    rss = np.empty(p + 1)
    rss[0] = G.sum() / m                                    # all zeros: ||z_train||^2 / m
    rss[1:] = rss[0] - np.cumsum(step) / m
    assert abs(rss[-1]) <= 1e-8 * max(1.0, rss[0])          # all ones fits exactly
    k_best = int(np.argmin(lam * np.arange(p + 1) + rss))
    gamma = np.zeros(p)
    gamma[order[:k_best]] = 1.0
    return gamma, primal_gram(G, m, lam, gamma)             # objective recomputed directly


def all_binary(k):
    """(2^k, k) array of every binary vector of length k."""
    idx = np.arange(1 << k)
    return ((idx[:, None] >> np.arange(k)) & 1).astype(float)


def solve_free_enum_split(QF, cF, max_entries=1 << 23):
    """
    Exact min of g' QF g + cF' g over {0,1}^f. Split into halves A, B:
    v = vA(gA) + vB(gB) + 2 gA' Q_AB gB, with the cross term for all pairs as one matrix product.
    """
    f = cF.size
    if f == 0:
        return np.zeros(0), 0.0
    QF = 0.5 * (QF + QF.T)
    a = f // 2
    A, B = np.arange(a), np.arange(a, f)
    SA, SB = all_binary(a), all_binary(f - a)
    vA = np.einsum("ra,ra->r", SA @ QF[np.ix_(A, A)], SA) + SA @ cF[A]
    vB = np.einsum("rb,rb->r", SB @ QF[np.ix_(B, B)], SB) + SB @ cF[B]
    PB = 2.0 * (QF[np.ix_(A, B)] @ SB.T)
    rows = max(1, max_entries // SB.shape[0])
    best_val, best = np.inf, (0, 0)
    for start in range(0, SA.shape[0], rows):
        blk = slice(start, start + rows)
        V = SA[blk] @ PB
        V += vA[blk, None]
        V += vB[None, :]
        r, c = np.unravel_index(int(np.argmin(V)), V.shape)
        if V[r, c] < best_val:
            best_val, best = V[r, c], (start + r, c)
    g = np.empty(f)
    g[A], g[B] = SA[best[0]], SB[best[1]]
    return g, best_val


def run_fold(i, X, XtX, b, z_train, lw_i, y_i, sigma_draws, lambdas, tol_fix, enum_max,
             incumbent_source, lars_iter, blas_threads=None, check=False):
    """Box relaxation, two incumbents, one-step screen, primal step and held-out prediction for fold i."""
    with threadpool_limits(limits=blas_threads):
        tm = dict(setup=0.0, rehline=0.0, sweep=0.0, lars=0.0, enum=0.0)

        t0 = time.perf_counter()
        n_all, p = X.shape
        keep = np.arange(n_all) != i
        X_train = X[keep] * b
        m = X_train.shape[0]
        G = (XtX - np.outer(X[i], X[i])) * np.outer(b, b)       # = X_train.T @ X_train
        Xz = G.sum(axis=1)                                       # = X_train.T @ z_train
        a = 2 * z_train / m                                      # centre of the quadratic term
        X_reh = np.sqrt(2 / m) * X_train.T                       # ReHLine feature matrix (p, m)
        U = np.ones((1, p))
        if check:
            assert np.allclose(G, X_train.T @ X_train)
            assert np.allclose(z_train, X_train.sum(axis=1))
        tm["setup"] += time.perf_counter() - t0

        # ---- LARS (comparison): whole path once per fold, every model scored for all lambdas ----
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            _, _, path = lars_path(X_train, z_train, Xy=Xz, Gram=G, method="lasso", max_iter=lars_iter)
        Gamma = np.unique(np.vstack([path.T > 0, path.T != 0]).astype(float), axis=0)
        Dm = Gamma - 1.0
        obj_lars = np.outer(Gamma.sum(axis=1), lambdas) + (np.einsum("kp,kp->k", Dm @ G, Dm) / m)[:, None]
        tm["lars"] += time.perf_counter() - t0

        L = len(lambdas)
        out = dict(fix0=np.zeros((L, p), bool), fix1=np.zeros((L, p), bool), gamma=np.zeros((L, p), bool),
                   gap=np.zeros(L), exact=np.zeros(L, bool), obj=np.zeros(L), bnd=np.zeros(L),
                   size=np.zeros(L, int), y_hat=np.zeros(L),
                   ub_sweep=np.zeros(L), ub_lars=np.zeros(L),
                   size_sweep=np.zeros(L, int), size_lars=np.zeros(L, int),
                   free_sweep=np.zeros(L, int), free_lars=np.zeros(L, int))

        Lambda_ws = None
        for k, lam in enumerate(lambdas):

            # ---- box relaxation and its dual bound ----
            t0 = time.perf_counter()
            V = (2 * Xz / m - lam).reshape(1, p)                 # = X_train.T @ a - lam
            if Lambda_ws is None:
                res = ReHLine_solver(X_reh, U, V, max_iter=5000, tol=1e-6)
            else:
                res = ReHLine_solver(X_reh, U, V, max_iter=5000, tol=1e-6, Lambda=Lambda_ws)
            Lambda_ws = res.Lambda
            u_hat = a + np.sqrt(2 / m) * res.beta
            s = X_train.T @ u_hat - lam                          # dual votes
            LB = z_train @ u_hat - 0.25 * m * (u_hat @ u_hat) - np.maximum(s, 0).sum()
            tm["rehline"] += time.perf_counter() - t0

            # ---- incumbent 1: threshold sweep of the relaxed solution ----
            t0 = time.perf_counter()
            g_sw, UB_sw = sweep_incumbent(G, m, lam, res.Lambda[0], s)
            tm["sweep"] += time.perf_counter() - t0

            # ---- incumbent 2: best LARS model at this lambda ----
            t0 = time.perf_counter()
            g_la = Gamma[int(np.argmin(obj_lars[:, k]))]
            UB_la = primal_gram(G, m, lam, g_la)
            tm["lars"] += time.perf_counter() - t0

            if check and k == 0:                                  # Gram objective = direct objective
                assert np.isclose(primal_obj_batch(X_train, z_train, g_sw[None, :], lam)[0], UB_sw)

            # ---- free-set size each incumbent would give (same dual point, only UB differs) ----
            abs_s = np.abs(s)
            out["free_sweep"][k] = p - np.sum(abs_s > UB_sw - LB + tol_fix * max(1.0, abs(UB_sw)))
            out["free_lars"][k] = p - np.sum(abs_s > UB_la - LB + tol_fix * max(1.0, abs(UB_la)))

            # ---- one-step screen with the chosen incumbent ----
            if incumbent_source == "sweep" or (incumbent_source == "best" and UB_sw <= UB_la):
                gamma_inc, UB = g_sw, UB_sw
            else:
                gamma_inc, UB = g_la, UB_la
            marg = tol_fix * max(1.0, abs(UB))
            assert min(UB_sw, UB_la) - LB >= -marg, (i, k, UB_sw, UB_la, LB)   # weak duality
            fix0_k = -s > UB - LB + marg                          # gamma_j = 0 in every optimum
            fix1_k = s > UB - LB + marg                           # gamma_j = 1 in every optimum
            assert not np.any(fix0_k & (gamma_inc == 1)) and not np.any(fix1_k & (gamma_inc == 0))
            F = np.flatnonzero(~(fix0_k | fix1_k))

            # ---- primal step: exact on small free sets, otherwise keep the incumbent ----
            t0 = time.perf_counter()
            gamma_hat, obj_k, exact_k = gamma_inc.copy(), UB, False
            if F.size <= enum_max:
                O = np.flatnonzero(fix1_k)
                QF = G[np.ix_(F, F)] / m
                cF = lam - 2.0 * (Xz[F] - G[np.ix_(F, O)].sum(axis=1)) / m
                gF, _ = solve_free_enum_split(QF, cF)
                g_try = gamma_inc.copy()
                g_try[F] = gF
                obj_try = primal_gram(G, m, lam, g_try)
                assert obj_try <= UB + marg, (i, k, obj_try, UB)  # exact solve cannot lose to the incumbent
                if obj_try < UB:
                    gamma_hat, obj_k = g_try, obj_try
                exact_k = True
            tm["enum"] += time.perf_counter() - t0

            out["fix0"][k], out["fix1"][k] = fix0_k, fix1_k
            out["gamma"][k] = gamma_hat > 0.5
            out["gap"][k] = UB - LB
            out["exact"][k] = exact_k
            out["obj"][k] = obj_k
            out["bnd"][k] = 0.0 if exact_k else max(obj_k - LB, 0.0) / lam
            out["size"][k] = int(gamma_hat.sum())
            out["y_hat"][k] = X[i] @ (b * gamma_hat)
            out["ub_sweep"][k], out["ub_lars"][k] = UB_sw, UB_la
            out["size_sweep"][k], out["size_lars"][k] = int(g_sw.sum()), int(g_la.sum())

        # plug-in log predictive density at every lambda: log sum_s W_is N(y_i | y_hat, sigma_s^2)
        out["lpd"] = logsumexp(lw_i[None, :] + norm.logpdf(y_i, out["y_hat"][:, None], sigma_draws[None, :]),
                               axis=1)
        out["time"] = tm
        return out


# ---------------- run ----------------
blas_threads = 1 if n_jobs > 1 else None      # one BLAS thread per worker when parallel


def fold_args(i):
    return (i, X, XtX, beta_loo[i], Z_loo[i], log_weights[i], y_vec[i], sigma_draws, lam_arr,
            tol_fix, enum_max, incumbent_source, lars_iter, blas_threads, i == folds[0])


t_start = time.perf_counter()
if n_jobs == 1:
    results = []
    for c, i in enumerate(folds):
        results.append(run_fold(*fold_args(i)))
        if c % 25 == 0:
            el = time.perf_counter() - t_start
            print(f"fold {c + 1}/{len(folds)}: {el:.0f} s elapsed, "
                  f"about {el / (c + 1) * (len(folds) - c - 1) / 60:.1f} min left", flush=True)
else:
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(run_fold)(*fold_args(i)) for i in folds)
wall = time.perf_counter() - t_start

# ---------------- assemble ----------------
stack = lambda key: np.stack([r[key] for r in results])
fix0, fix1, gamma_hat_all = stack("fix0"), stack("fix1"), stack("gamma")
n_free = p - fix0.sum(axis=2) - fix1.sum(axis=2)
gap, exact, obj_hat, bnd_gap = stack("gap"), stack("exact"), stack("obj"), stack("bnd")
size_hat, y_hat, lpd = stack("size"), stack("y_hat"), stack("lpd")
ub_sweep, ub_lars = stack("ub_sweep"), stack("ub_lars")
size_sweep, size_lars = stack("size_sweep"), stack("size_lars")
free_sweep, free_lars = stack("free_sweep"), stack("free_lars")
times = pd.DataFrame([r["time"] for r in results])

# ---------------- predictive scores ----------------
nf = len(folds)
yv, ypl = y_vec[folds], y_pred_loo[folds]
sq_err = (yv[:, None] - y_hat) ** 2
abs_err = np.abs(yv[:, None] - y_hat)
dss_err = (ypl[:, None] - y_hat) ** 2                       # distance to the gamma = 1 prediction
lpd_full = logsumexp(log_weights[folds] + norm.logpdf(yv[:, None], ypl[:, None], sigma_draws[None, :]),
                     axis=1)
mse_full = np.mean((yv - ypl) ** 2)
elpd_diff = lpd - lpd_full[:, None]                         # paired, per fold
se = lambda arr: arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])

# ---------------- sweep vs LARS ----------------
d_ub = (ub_lars - ub_sweep) / lam_arr                       # > 0: sweep found the lower objective
sweep_better, lars_better = d_ub > 1e-8, d_ub < -1e-8

summary = pd.DataFrame({
    "lambda": lam_arr,
    "size_mean": size_hat.mean(0),
    "mse": sq_err.mean(0),
    "mse_se": se(sq_err),
    "mae": abs_err.mean(0),
    "elpd": lpd.sum(0),
    "elpd_diff_vs_full": elpd_diff.sum(0),
    "elpd_diff_se": np.sqrt(nf) * elpd_diff.std(0, ddof=1),
    "dss_mse": dss_err.mean(0),
    "frac_exact": exact.mean(0),
    "free_median": np.median(n_free, 0),
    "free_q90": np.quantile(n_free, 0.9, axis=0),
    "bnd_over_lam_max": bnd_gap.max(0),
    "sweep_better": sweep_better.mean(0),
    "lars_better": lars_better.mean(0),
    "ub_diff_median": np.median(d_ub, 0),                   # (UB_lars - UB_sweep) / lambda
    "free_sweep_median": np.median(free_sweep, 0),
    "free_lars_median": np.median(free_lars, 0),
})
pd.set_option("display.width", 250)
print(summary.iloc[::5].round(4).to_string(index=False))

print(f"\n{nf} folds x {lam_arr.size} lambdas, wall time {wall / 60:.1f} min, incumbent = {incumbent_source}")
print(f"objective: sweep better in {sweep_better.mean():.1%}, LARS better in {lars_better.mean():.1%}, "
      f"tied in {1 - sweep_better.mean() - lars_better.mean():.1%} of (fold, lambda)")
print(f"largest LARS advantage {max(-d_ub.min(), 0):.3g} lambda, largest sweep advantage {max(d_ub.max(), 0):.3g} lambda")
print(f"certifiable by screen + enumeration: with sweep {np.mean(free_sweep <= enum_max):.1%}, "
      f"with LARS {np.mean(free_lars <= enum_max):.1%}")
T = times.sum()
print(f"incumbent time: sweep {T['sweep']:.1f} s ({T['sweep'] / nf * 1e3:.0f} ms per fold for all "
      f"{lam_arr.size} lambdas), LARS {T['lars']:.1f} s ({T['lars'] / nf * 1e3:.0f} ms per fold)")
print("all stages (s):", T.round(1).to_dict())

# ---------------- lambda choice ----------------
mse_v, mse_se_v = summary["mse"].values, summary["mse_se"].values
k_min = int(np.argmin(mse_v))
ok = mse_v <= mse_v[k_min] + mse_se_v[k_min]
k_1se = int(np.flatnonzero(ok)[np.argmax(lam_arr[ok])])     # sparsest lambda within 1 SE
k_elpd = int(np.argmax(summary["elpd"].values))
print(f"gamma = 1 baseline: mse {mse_full:.4g}, elpd {lpd_full.sum():.1f}")
print(f"min MSE at lambda={lam_arr[k_min]:.4g} (size {size_hat[:, k_min].mean():.1f}), "
      f"1-SE at lambda={lam_arr[k_1se]:.4g} (size {size_hat[:, k_1se].mean():.1f}), "
      f"max elpd at lambda={lam_arr[k_elpd]:.4g}")

# ---------------- figure ----------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].fill_between(lam_arr, mse_v - mse_se_v, mse_v + mse_se_v, alpha=0.25)
ax[0].plot(lam_arr, mse_v, label="CV MSE (1 SE band)")
ax[0].axhline(mse_full, ls="--", c="k", label="gamma = 1 (LOO posterior mean)")
ax[0].axvline(lam_arr[k_1se], ls=":", c="r", label="1-SE choice")
ax[0].set_xlabel("lambda"); ax[0].set_ylabel("held-out MSE"); ax[0].legend(loc="upper left")
ax0b = ax[0].twinx()
ax0b.plot(lam_arr, summary["size_mean"], c="grey", alpha=0.7)
ax0b.set_ylabel("mean model size", color="grey")

ax[1].plot(lam_arr, summary["sweep_better"], label="sweep strictly better")
ax[1].plot(lam_arr, summary["lars_better"], label="LARS strictly better")
ax[1].plot(lam_arr, summary["frac_exact"], label="certified optimal")
ax[1].set_xlabel("lambda"); ax[1].set_ylabel("fraction of folds"); ax[1].set_ylim(0, 1); ax[1].legend()
fig.tight_layout()
fig.savefig("cv_lambda.png", dpi=150)

# ---------------- save ----------------
summary.to_csv("cv_lambda_summary.csv", index=False)
np.savez_compressed("cv_results.npz", folds=folds, lambdas=lam_arr, y_hat=y_hat, gamma_hat=gamma_hat_all,
                    exact=exact, obj_hat=obj_hat, gap=gap, bnd_gap=bnd_gap, n_free=n_free,
                    ub_sweep=ub_sweep, ub_lars=ub_lars, free_sweep=free_sweep, free_lars=free_lars,
                    size_sweep=size_sweep, size_lars=size_lars, lpd=lpd, lpd_full=lpd_full)
