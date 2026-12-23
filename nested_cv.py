# -*- coding: utf-8 -*-
"""
Nested Cross-Validation of the Ensemble (Optional)
==================================================

The outer 5 folds estimate the error, the inner 3 folds select the hyperparameters,
and the members are combined by the inverse of their inner error. Use this script
when you tune the ensemble for your own application, because the error of a tuned
model on the data that selected it is too optimistic.

The article does not use this script: its hyperparameters were fixed in advance, and
its held-out errors come from a single 80/20 split (Section 2.5, Supplementary
Material S2), as in scenario_ml_framework.py.

The samples come from scenario_ml_framework.py. They are simulated, so the results show
how well the ensemble learns the scoring relation and not how well it predicts events.

Usage:
    python nested_cv.py                 all 5,000 samples, about 5 minutes on 9 cores
    python nested_cv.py --samples 1000  quick run, about 1 minute

Results are written to outputs/nested_cv/.

Authors: Konstantinos Pappas and Zainab Ashkanani
Version: 1.1
License: MIT
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.parallel import Parallel, delayed

from scenario_ml_framework import OUT_DIR, ScenarioPredictor, cb, lgb, xgb

SEED = 42
N_OUTER = 5
N_INNER = 3


def candidates():
    """Members of the ensemble and the hyperparameters to choose from. Each fit uses one core."""
    members = {}
    if xgb is not None:
        members['XGBoost'] = (xgb.XGBRegressor(n_estimators=200, learning_rate=0.1, random_state=SEED, n_jobs=1),
                              {'max_depth': [3, 6]})
    if lgb is not None:
        members['LightGBM'] = (lgb.LGBMRegressor(n_estimators=200, learning_rate=0.1, random_state=SEED,
                                                 n_jobs=1, verbose=-1),
                               {'num_leaves': [15, 31]})
    if cb is not None:
        members['CatBoost'] = (cb.CatBoostRegressor(iterations=200, learning_rate=0.1, random_seed=SEED,
                                                    thread_count=1, verbose=False, allow_writing_files=False),
                               {'depth': [4, 6]})
    members['RandomForest'] = (RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=SEED),
                               {'max_depth': [None, 12]})
    members['ExtraTrees'] = (ExtraTreesRegressor(n_estimators=100, random_state=SEED), {'max_depth': [None, 12]})
    # The scaler is part of the member, so it is fitted on the training folds only
    network = MLPRegressor(learning_rate_init=0.005, max_iter=2000, early_stopping=True, random_state=SEED)
    members['NeuralNetwork'] = (make_pipeline(StandardScaler(), network),
                                {'mlpregressor__hidden_layer_sizes': [(64, 32), (128, 64)]})
    return members


def fit_member(model, grid, X_train, y_train, X_test):
    """Choose the hyperparameters on the inner folds. Returns the inner error and the predictions for X_test."""
    search = GridSearchCV(model, grid, cv=N_INNER, scoring='neg_mean_squared_error')
    search.fit(X_train, y_train)
    return -search.best_score_, search.predict(X_test)


def nested_cv(X, y, scenarios):
    """One row per outer fold and scenario, with R2 and mean absolute error on the outer test fold."""
    members = candidates()
    folds = list(KFold(n_splits=N_OUTER, shuffle=True, random_state=SEED).split(X))
    tasks = [(f, j, name) for f in range(N_OUTER) for j in range(len(scenarios)) for name in members]
    results = Parallel(n_jobs=-1, verbose=1)(
        delayed(fit_member)(*members[name], X[folds[f][0]], y[folds[f][0], j], X[folds[f][1]])
        for f, j, name in tasks)
    results = dict(zip(tasks, results))

    rows = []
    for f, (_, test) in enumerate(folds):
        predicted = np.empty((len(test), len(scenarios)))
        for j in range(len(scenarios)):
            errors, values = zip(*[results[f, j, name] for name in members])
            predicted[:, j] = np.average(values, axis=0, weights=[1 / (e + 1e-6) for e in errors])
        predicted = np.abs(predicted)
        predicted = predicted / predicted.sum(axis=1, keepdims=True)
        for j, scenario in enumerate(scenarios):
            rows.append({'fold': f + 1, 'scenario': scenario,
                         'r2': r2_score(y[test, j], predicted[:, j]),
                         'mae_pct_points': 100 * mean_absolute_error(y[test, j], predicted[:, j])})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Nested cross-validation of the ensemble")
    parser.add_argument('--samples', type=int, default=None, help="number of simulated samples (default: 5000)")
    args = parser.parse_args()

    predictor = ScenarioPredictor()
    df, shares = predictor.generate_training_data(args.samples)
    print(f"Nested cross-validation: {len(df)} samples, {N_OUTER} outer and {N_INNER} inner folds")
    results = nested_cv(df.to_numpy(), shares, predictor.scenarios)
    summary = (results.groupby('scenario', sort=False)
               .agg(r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'),
                    mae_mean=('mae_pct_points', 'mean'), mae_sd=('mae_pct_points', 'std')))
    print("\nR2 and mean absolute error (percentage points) over the outer folds")
    print(summary.round(4).to_string())

    out = os.path.join(OUT_DIR, "nested_cv")
    os.makedirs(out, exist_ok=True)
    results.to_csv(os.path.join(out, 'folds.csv'), index=False)
    summary.to_csv(os.path.join(out, 'summary.csv'))
    print(f"\nTables are in {out}")


if __name__ == "__main__":
    main()
