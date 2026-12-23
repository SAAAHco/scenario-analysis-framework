# -*- coding: utf-8 -*-
"""
Verification of the Weights and of the Framework
================================================

Part A. Criterion weights from the pairwise comparison matrix (AHP)
        Recomputes Supplementary Table S6 of the article.
Part B. Robustness of the 2025 ranking to the criterion weights
        Recomputes the shares of Supplementary Table S8 and the Monte Carlo weight
        test of Section 2.3.3, from the criterion scores of Supplementary Table S7.
Part C. The same weight test for the example in monte_carlo_framework.py, and basic
        checks of the simulated samples of scenario_ml_framework.py

The published value is printed next to every recomputed value of Parts A and B.
Results are written to outputs/verification/.

Reference:
    Pappas K and Ashkanani Z (2026) The Northern Sea Route to 2035: maritime
    infrastructure, governance, and geopolitical competition in the Arctic.
    Front. Mar. Sci. 13:2016860. doi: 10.3389/fmars.2026.2016860

Authors: Konstantinos Pappas and Zainab Ashkanani
Version: 1.1
License: MIT
"""

import os

import numpy as np
import pandas as pd

from monte_carlo_framework import OUT_DIR, MonteCarloMCDA
from scenario_ml_framework import ScenarioPredictor

# ----------------------------------------------------------------- values of the article

# Supplementary Table S6: comparison matrix, in the order capability, momentum,
# feasibility, synergy, and the weights used in the article
COMPARISONS = np.array([[1, 2, 3, 4],
                        [1 / 2, 1, 2, 3],
                        [1 / 3, 1 / 2, 1, 2],
                        [1 / 4, 1 / 3, 1 / 2, 1]])
WEIGHTS = np.array([0.467, 0.277, 0.160, 0.096])

# Supplementary Table S7: criterion scores of the 2025 assessment
ARTICLE_SCENARIOS = ['Sino-Russian Partnership', 'Russian Consolidation',
                     'Fragmented Competition', 'Western Coalition']
ARTICLE_CRITERIA = np.array([[0.755, 0.596, 0.528, 0.794],
                             [0.722, 0.523, 0.765, 0.000],
                             [0.322, 0.200, 0.300, 0.000],
                             [0.317, 0.205, 0.027, 0.054]])

# Supplementary Table S8: shares in percent, in the order of ARTICLE_SCENARIOS
PUBLISHED_SHARES = {
    'Analytic hierarchy process': (38.7, 34.5, 14.5, 12.2),
    'Equal weights': (43.8, 32.9, 13.5, 9.9),
    'Rank-sum': (38.9, 35.0, 14.5, 11.6),
    'Rank-order centroid': (37.8, 34.9, 14.7, 12.6),
    'Rank-reciprocal': (39.3, 34.1, 14.4, 12.2),
    'Reversed rank order': (53.0, 28.3, 11.3, 7.4),
}
# Section 2.3.3: percentage of draws that keep the full ordering, by relative standard
# deviation of the weights
PUBLISHED_ORDER_KEPT = {0.10: 100.0, 0.20: 100.0, 0.30: 99.7, 0.50: 95.2}
ARTICLE_SEED = 20261124

RANDOM_INDEX = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


# ----------------------------------------------------------------- functions

def ahp_weights(matrix):
    """Weights (principal eigenvector), largest eigenvalue, and consistency ratio of a comparison matrix."""
    matrix = np.asarray(matrix, dtype=float)
    n = len(matrix)
    values, vectors = np.linalg.eig(matrix)
    k = values.real.argmax()
    weights = np.abs(vectors[:, k].real)
    largest = values[k].real
    ratio = (largest - n) / (n - 1) / RANDOM_INDEX[n] if n > 2 else 0.0
    return weights / weights.sum(), largest, ratio


def weighting_schemes(reference):
    """Alternative weights for criteria listed from most to least important."""
    n = len(reference)
    rank = np.arange(1, n + 1)
    return {
        'Analytic hierarchy process': np.asarray(reference, dtype=float),
        'Equal weights': np.full(n, 1 / n),
        'Rank-sum': rank[::-1] / rank.sum(),
        'Rank-order centroid': np.array([(1 / rank[i:]).sum() / n for i in range(n)]),
        'Rank-reciprocal': (1 / rank) / (1 / rank).sum(),
        'Reversed rank order': np.asarray(reference, dtype=float)[::-1],
    }


def order_kept(criteria, weights, relative_sd, n_draws=10000, rng=None):
    """
    Percentage of draws in which the full ordering of the scenarios stays the same when
    the weights are drawn from normal distributions truncated at zero and rescaled to 1.
    """
    rng = rng or np.random.default_rng(42)
    weights = np.asarray(weights, dtype=float)
    draws = np.empty((0, len(weights)))
    while len(draws) < n_draws:
        w = rng.normal(weights, relative_sd * weights, size=(4 * n_draws, len(weights)))
        draws = np.vstack([draws, w[(w > 0).all(axis=1)]])
    draws = draws[:n_draws]
    draws = draws / draws.sum(axis=1, keepdims=True)
    order = np.argsort(-(draws @ criteria.T), axis=1)
    return 100 * float((order == np.argsort(-(criteria @ weights))).all(axis=1).mean())


# ----------------------------------------------------------------- parts

def part_a():
    print("PART A. Weights from the comparison matrix (Supplementary Table S6)")
    weights, largest, ratio = ahp_weights(COMPARISONS)
    print("  Weights            :", ", ".join(f"{w:.3f}" for w in weights),
          " published: 0.467, 0.277, 0.160, 0.095")
    print(f"  Largest eigenvalue : {largest:.3f}  published: 4.031")
    print(f"  Consistency ratio  : {ratio:.3f}  published: 0.011 (acceptable below 0.10)")
    print("  The article uses 0.096 for synergy, so that the rounded weights sum to 1.")


def part_b(out):
    print("\nPART B. Robustness of the 2025 ranking to the weights")
    rows = []
    for name, weights in weighting_schemes(WEIGHTS).items():
        scores = ARTICLE_CRITERIA @ weights
        shares = 100 * scores / scores.sum()
        rows.append({'scheme': name, **dict(zip(ARTICLE_SCENARIOS, shares.round(2))),
                     'published': ", ".join(f"{v:.1f}" for v in PUBLISHED_SHARES[name]),
                     'same_order': bool((np.argsort(-scores) == np.argsort(-(ARTICLE_CRITERIA @ WEIGHTS))).all())})
    table = pd.DataFrame(rows)
    print("  Shares in percent under six weighting schemes (Supplementary Table S8)")
    print(table.to_string(index=False))
    print("  Table S7 gives the criterion scores to three decimals, so the last digit can differ.")
    table.to_csv(os.path.join(out, 'weighting_schemes.csv'), index=False)

    rng = np.random.default_rng(ARTICLE_SEED)
    rows = [{'relative_sd': sd, 'order_kept_pct': order_kept(ARTICLE_CRITERIA, WEIGHTS, sd, rng=rng),
             'published_pct': published} for sd, published in PUBLISHED_ORDER_KEPT.items()]
    table = pd.DataFrame(rows)
    print("  Draws of the weights that keep the full ordering, 10,000 per row (Section 2.3.3)")
    print(table.round(2).to_string(index=False))
    table.to_csv(os.path.join(out, 'weight_robustness_article.csv'), index=False)


def part_c(out):
    print("\nPART C. Checks of the example configurations")
    engine = MonteCarloMCDA()
    criteria = engine.central_criteria()
    order = [engine.scenarios[i] for i in np.argsort(-(criteria @ engine.weights))]
    print("  monte_carlo_framework.py, ranking at the central values: " + " > ".join(order))
    table = pd.DataFrame([{'relative_sd': sd, 'order_kept_pct': order_kept(criteria, engine.weights, sd)}
                          for sd in PUBLISHED_ORDER_KEPT])
    print(table.round(2).to_string(index=False))
    table.to_csv(os.path.join(out, 'weight_robustness_example.csv'), index=False)

    predictor = ScenarioPredictor()
    df, shares = predictor.generate_training_data()
    scores, _ = predictor.evaluate(df)
    n_inputs = len(predictor.baseline.VARIABLES)
    single = pd.concat([predictor.create_engineered_features(df.iloc[[i], :n_inputs]) for i in range(50)])
    checks = {
        'no missing or infinite value': bool(np.isfinite(df.to_numpy()).all() and np.isfinite(shares).all()),
        'no negative score': bool((scores >= 0).all()),
        'shares sum to 1 in every sample': bool(np.allclose(shares.sum(axis=1), 1)),
        'features do not depend on the other samples': bool(np.allclose(single.to_numpy(), df.iloc[:50].to_numpy())),
    }
    print(f"  scenario_ml_framework.py: {len(df)} samples, {n_inputs} inputs, "
          f"{df.shape[1] - n_inputs} derived features")
    for name, passed in checks.items():
        print(f"    {'passed' if passed else 'FAILED'}: {name}")
    if not all(checks.values()):
        raise SystemExit("At least one check failed")


def main():
    out = os.path.join(OUT_DIR, "verification")
    os.makedirs(out, exist_ok=True)
    pd.set_option('display.width', 200, 'display.max_columns', 20)
    part_a()
    part_b(out)
    part_c(out)
    print(f"\nTables are in {out}")


if __name__ == "__main__":
    main()
