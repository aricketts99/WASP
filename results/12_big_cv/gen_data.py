#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 12:27:02 2026

@author: andrew
"""


import csv
from itertools import product

import numpy as np
import pandas as pd

# --------------------------------------------------
# Configuration
# --------------------------------------------------

X_PATH = "X_big_cv.csv"
OUTPUT_PATH = "parameters_big_cv.csv"

p = 600

lambda_grid = np.linspace(0.0, 1.0, 100)
l_values = [1, 2, 4, 8, 16]

# --------------------------------------------------
# Determine number of observations
# --------------------------------------------------

X = pd.read_csv(X_PATH).to_numpy(dtype=np.float64)

n, p_actual = X.shape

assert p_actual == p, f"Expected p={p}, got {p_actual}"

folds = range(1, n + 1)

# --------------------------------------------------
# Generate parameter CSV
# --------------------------------------------------

total_jobs = (
    len(lambda_grid)
    * len(folds)
    * len(l_values)
)

with open(OUTPUT_PATH, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(["lambda", "n_folds", "l", "seed"])

    for lam, fold, l in product(
        lambda_grid,
        folds,
        l_values
    ):
        writer.writerow([
            lam,
            fold,
            l
        ])

print(f"Saved {total_jobs:,} experiments to {OUTPUT_PATH}")
