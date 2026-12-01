#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 14 14:10:15 2026

@author: andrew
"""


# 1. Initialize L binary centers using Kmeans
# 2. REPEAT until convergence:
#       a. ASSIGNMENT: Assign each sample to the nearest center (min DSS loss)
#       b. UPDATE: For each center, compute cluster mean, then find optimal binary center via LARS/IHT
#       c. CHECK: Calculate total loss, stop if change is small
# 3. RETURN best centers

import numpy as np
from sklearn.cluster import AgglomerativeClustering,KMeans, MiniBatchKMeans
from rehline import ReHLine


def solve_uk(Xt, y_ell, lam, Lambda_init=None, tol=1e-6, max_iter=5000):
    """
    argmin_u  sum_j max(0, x_j^T u - lam) + (n/4)||u - y_ell/(2n)||^2

    Inputs
    ------
    Xt          : (p, n) array, X.T made once outside, e.g. np.ascontiguousarray(X.T)
    y_ell       : (n,) mean prediction vector for the cluster
    lam         : float
    Lambda_init : (1, p) dual from the previous call for this cluster, or None
    Returns
    -------
    u_k    : (n,) primal solution of the u-problem
    Lambda : (1, p) dual solution, store it for the next warm start
    """
    p, n = Xt.shape
    s = np.sqrt(2.0 / n)
    c = y_ell / (2.0 * n)

    U = np.full((1, p), s)
    V = (Xt @ c - lam).reshape(1, p)

    warm = Lambda_init is not None
    clf = ReHLine(C=1.0, U=U, V=V, tol=tol, max_iter=max_iter,
                  warm_start=1 if warm else 0)
    if warm:
        clf._Lambda = Lambda_init.copy()
    clf.fit(Xt)
    
    Lambda = clf._Lambda.copy()
    u_k = c + s * clf.coef_
    return u_k, Lambda

def wass_approx_dss_dual(l,samples,lambda_,r_state,X,G):
    m = samples.shape[0]
    n = float(X.shape[0])
    inv_n = np.power(n,-1)
    
    
    kmeans = KMeans(n_clusters=l, init='k-means++', random_state=r_state,n_init=10)
    labelling = kmeans.fit_predict(samples)

    labels,counts = np.unique(labelling, return_counts=True)
    weights = counts/m
    #print('WEIGHTS: '+str(weights))
    centres = np.zeros((l,n))
    
    Xt = np.ascontiguousarray(X.T)          # once
    Lambdas = [None] * l
    
    #Loop over all Kmeans clusters to create voronoi cells of samples
    #and compute the centre.
    #Centre computation is done by solving using cvxpy for the dual formulation
    for voronoi_cell in labels:
        #Get all the samples in the cell,calculate the mean vector and
        #get the predicitions.
        cell = samples[labelling == voronoi_cell]
        y = cell.mean(axis=0)
        u_k, Lambdas[voronoi_cell] = solve_uk(Xt, y, lambda_, Lambda_init=Lambdas[voronoi_cell])
        
    return


# import time
# import cvxpy as cp

# rng = np.random.default_rng(0)
# n, p, m, L = 1000, 5_000, 2000, 10

# X = rng.standard_normal((n, p))
# Xt = np.ascontiguousarray(X.T)
# samples = rng.standard_normal((m, n))          # samples must live in R^n

# y = samples.mean(axis=0) + 0.5 * rng.standard_normal(n)
# c = y / (2 * n)
# lam = np.quantile(Xt @ c, 0.7)                 # makes ~30% of hinges active, so it's non-trivial


# def cvx_ref(y, lam):
#     c = y / (2 * n)
#     u = cp.Variable(n)
#     obj = cp.sum(cp.pos(Xt @ u - lam)) + (n / 4) * cp.sum_squares(u - c)
#     cp.Problem(cp.Minimize(obj)).solve()
#     return u.value


# # 1. cold solve vs cvxpy
# u_ref = cvx_ref(y, lam)
# u_cold, Lam = solve_uk(Xt, y, lam)
# print("cold vs cvxpy  max|diff|:", np.abs(u_cold - u_ref).max())
# print("Lambda shape:", Lam.shape, " range:", Lam.min(), Lam.max(),
#       " #strictly inside (0,1):", ((Lam > 1e-8) & (Lam < 1 - 1e-8)).sum())
# # 3. warm start from a nearby y should give the same answer
# y2 = y + 0.05 * rng.standard_normal(n)
# u_ref2 = cvx_ref(y2, lam)

# t = time.perf_counter(); u_c2, _ = solve_uk(Xt, y2, lam); t_cold = time.perf_counter() - t
# t = time.perf_counter(); u_w2, _ = solve_uk(Xt, y2, lam, Lambda_init=Lam); t_warm = time.perf_counter() - t
# print("cold2 vs cvxpy max|diff|:", np.abs(u_c2 - u_ref2).max())
# print("warm2 vs cvxpy max|diff|:", np.abs(u_w2 - u_ref2).max())
# print(f"time cold {t_cold:.4f}s  warm {t_warm:.4f}s")


# def time_it(f, repeats=5):
#     ts = []
#     for _ in range(repeats):
#         t = time.perf_counter(); out = f(); ts.append(time.perf_counter() - t)
#     return min(ts), out          # min is the least noisy estimate

# # cvxpy: build once, then solve (parameters let you reuse the problem)
# u_var = cp.Variable(n)
# c_par = cp.Parameter(n)
# lam_par = cp.Parameter()
# prob = cp.Problem(cp.Minimize(cp.sum(cp.pos(Xt @ u_var - lam_par))
#                               + (n / 4) * cp.sum_squares(u_var - c_par)))

# def cvx_solve(y, lam, solver=None):
#     c_par.value = y / (2 * n)
#     lam_par.value = lam
#     prob.solve(solver=solver)
#     return u_var.value

# # warm-up so one-off setup costs aren't counted
# cvx_solve(y, lam); solve_uk(Xt, y, lam)

# t_cvx,  u_cvx  = time_it(lambda: cvx_solve(y2, lam))
# t_cvxw, u_cvxw = time_it(lambda: cvx_solve(y2, lam, solver=None))   # see note below
# t_cold, (u_c2, _) = time_it(lambda: solve_uk(Xt, y2, lam))
# t_warm, (u_w2, _) = time_it(lambda: solve_uk(Xt, y2, lam, Lambda_init=Lam))

# print(f"cvxpy        {t_cvx:.4f}s")
# print(f"ReHLine cold {t_cold:.4f}s")
# print(f"ReHLine warm {t_warm:.4f}s")
# print("speedup vs cvxpy (cold):", t_cvx / t_cold, " (warm):", t_cvx / t_warm)