# Scenario-Based Geopolitical Analysis Framework

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25557590.svg)](https://doi.org/10.5281/zenodo.25557590)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A general framework for comparing geopolitical and strategic scenarios. It combines multi-criteria decision analysis (MCDA), a machine learning ensemble, and Monte Carlo simulation.

The framework accompanies this article:

> Pappas K and Ashkanani Z (2026) The Northern Sea Route to 2035: maritime infrastructure, governance, and geopolitical competition in the Arctic. *Front. Mar. Sci.* 13:2016860. doi: [10.3389/fmars.2026.2016860](https://doi.org/10.3389/fmars.2026.2016860)

This repository holds the general framework with example values. The scripts that produced every number in the article, the original analysis scripts, and the 5,000 training samples are published with the article as Supplementary Code.

---

## Files

| File | What it does |
|------|--------------|
| `scenario_ml_framework.py` | Scores the scenarios, fits the six-member ensemble as a check of the scoring relation, and runs the Monte Carlo simulation |
| `monte_carlo_framework.py` | Monte Carlo simulation of the composite MCDA score; needs no other file |
| `methods_verification.py` | Recomputes the criterion weights and the weight tests published in the article, and checks the two examples |
| `nested_cv.py` | Optional nested cross-validation, for users who tune the ensemble |
| `CODEBOOK_TEMPLATE.md` | Template for documenting your variables |
| `requirements.txt` | Python packages |
| `CITATION.cff` | Citation data |
| `CHANGELOG.md` | Changes in each version |

---

## Quick start

```bash
git clone https://github.com/SAAAHco/scenario-analysis-framework.git
cd scenario-analysis-framework
pip install -r requirements.txt

python scenario_ml_framework.py    # scoring relation, ensemble, and Monte Carlo simulation
python monte_carlo_framework.py    # Monte Carlo simulation of the composite score
python methods_verification.py     # published weights and weight tests
python nested_cv.py                # optional, takes about 5 minutes
```

The scripts need no input files and can run in any order. Results are written to `outputs/`, which is created on the first run. To use another folder, set the environment variable `SAF_OUT`.

---

## How to read the results

- **Shares are not probabilities.** A share is the score of one scenario divided by the sum of all scores. It describes a relative position within the model. When the score of one scenario rises, the shares of the others fall even if nothing else has changed, so read the scores together with the shares.
- **The ensemble is a check of the relation.** It is trained on simulated samples. A low held-out error shows that it has learned the scoring relation. It is not evidence of accuracy in the real world.
- **The decay rates and growth terms are assumptions.** The Monte Carlo simulation therefore runs twice: with uncertain inputs only, and with uncertain rates as well. Compare how often each scenario ranks first in the two runs.
- **Intervals are percentiles of the simulated draws** (2.5th to 97.5th). They are not confidence intervals of an estimate.

---

## Adapting the framework

### `scenario_ml_framework.py`

1. **Settings.** Edit `ScenarioConfig`. The lists `COLORS`, `DECAY`, and `GROWTH` hold one value per scenario, in the order of `SCENARIOS`. Use two or more scenarios.

   ```python
   SCENARIOS = ['Partnership', 'Dominance', 'Competition', 'Coalition']
   COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
   DECAY = [0.043, 0.043, 0.14, 0.14]
   GROWTH = [0.20, 0.15, 0.02, 0.10]
   MCDA_WEIGHTS = {'capability': 0.467, 'momentum': 0.277, 'feasibility': 0.160, 'synergy': 0.096}
   ```

2. **Inputs.** List your variables in `BaselineParameters.VARIABLES`. The limits `min` and `max` are optional.

   ```python
   'actor_a_capability': {
       'baseline': 40, 'distribution': 'normal', 'params': {'mean': 40, 'std': 5}, 'min': 0},
   ```

   | Distribution | Parameters |
   |--------------|------------|
   | `normal`, `lognormal` | `mean`, `std` |
   | `uniform` | `low`, `high` |
   | `beta` | `alpha`, `beta` |
   | `triangular` | `low`, `mode`, `high` |

3. **Scenario logic.** Edit `create_engineered_features` and `score_scenarios`. The second method must return one column per scenario.

### `monte_carlo_framework.py`

Edit `MCDAConfig` and `ParameterConfig`. For each scenario, give a criterion directly or list all of its components.

### Weights

`methods_verification.py` contains `ahp_weights`, which returns the weights and the consistency ratio of your own pairwise comparison matrix, and `order_kept`, which tests how often the ranking survives a change in the weights.

---

## Methods

### Composite score

```
L = α × C + β × M + γ × F + δ × S
```

| Criterion | Weight | Components |
|-----------|--------|------------|
| Capability (C) | α = 0.467 | infrastructure and assets |
| Momentum (M) | β = 0.277 | 0.40 × investment + 0.35 × growth + 0.25 × resilience |
| Feasibility (F) | γ = 0.160 | timeline × governance / (1 + ln(entities) × friction) |
| Synergy (S) | δ = 0.096 | complementarity × integration / conflict index |

The weights come from an analytic hierarchy process. In the article, the authors entered the pairwise comparisons. `scenario_ml_framework.py` uses simpler versions of the feasibility and synergy terms.

### Temporal factor and shares

The score of each scenario is multiplied by `exp(-decay × t) × (1 + growth × t)`, where `t` is the number of years from the baseline to the target year. The share is the result divided by the sum over all scenarios.

### Ensemble

The algorithms and hyperparameters are those of the article (Supplementary Material S2). They are fixed and not tuned. The members are weighted by the inverse of their held-out error.

| Member | Settings |
|--------|----------|
| XGBoost | 500 trees, depth 8, learning rate 0.01 |
| LightGBM | 500 trees, depth 8, 31 leaves, learning rate 0.01 |
| CatBoost | 500 iterations, depth 8, learning rate 0.01 |
| Random forest | 300 trees, depth 12 |
| Extra trees | 300 trees, depth 12 |
| Neural network | layers of 256, 128, 64, and 32 units, early stopping on 10% of the training samples |

XGBoost, LightGBM, and CatBoost are optional. A member that is not installed is skipped. This changes only the check with the ensemble, because the shares are computed directly from the scoring relation.

### Number of draws

The examples use 10,000 draws. The article uses these numbers:

| Analysis in the article | Number | Section |
|-------------------------|--------|---------|
| Uncertainty layers | 200,000 draws per layer | 2.6.3 |
| Test of the criterion weights | 10,000 draws per level | 2.3.3 |
| Threshold identification | 10,000 draws | 3.7 |
| Training samples of the ensemble | 5,000 samples | 2.4 |

---

## Output files

| Folder | Files |
|--------|-------|
| `outputs/scenario_ml/` | `training_data.csv`, `ensemble_members.csv`, `baseline_shares.csv`, `monte_carlo_summary.csv`, `monte_carlo_inputs.csv`, `monte_carlo_inputs_and_rates.csv`, `feature_importance.csv`, `config.json`, and three figures |
| `outputs/monte_carlo/` | `shares.csv`, `scores.csv`, `statistics.csv`, `pairwise_comparison.csv`, and two figures |
| `outputs/verification/` | `weighting_schemes.csv`, `weight_robustness_article.csv`, `weight_robustness_example.csv` |
| `outputs/nested_cv/` | `folds.csv`, `summary.csv` |

---

## Citation

If you use this framework, please cite the article and the software:

```bibtex
@article{PappasAshkanani2026,
  author  = {Pappas, Konstantinos and Ashkanani, Zainab},
  title   = {The {Northern Sea Route} to 2035: maritime infrastructure, governance, and geopolitical competition in the {Arctic}},
  journal = {Frontiers in Marine Science},
  volume  = {13},
  pages   = {2016860},
  year    = {2026},
  doi     = {10.3389/fmars.2026.2016860}
}

@software{PappasAshkanani2026software,
  author    = {Pappas, Konstantinos and Ashkanani, Zainab},
  title     = {Scenario-Based Geopolitical Analysis Framework},
  version   = {1.1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25557590}
}
```

---

## License

MIT License, see [LICENSE](LICENSE).

---


## Contact

Dr. Ashkanani at Ashkanani@saaah.co and Ashkanani@tamu.edu

---

## Questions and contributions

Open an issue or a pull request in this repository, or write to the corresponding author named in the article.
