# Changes

## Version 1.1 (December 2026)

This version matches the published article (Pappas and Ashkanani, 2026, *Frontiers in Marine Science*). Version 1.0 was prepared for an earlier manuscript. The example results differ from those of version 1.0 because of the corrections below.

**Citation and authors**

- Article, authors, license holders, and repository address added
- `CITATION.cff` added

**Corrections**

- All scripts run from a fresh copy without input files. In version 1.0, `methods_verification.py` and `nested_cv.py` needed a data file that was not in the repository.
- The momentum index uses fixed references. Version 1.0 scaled it by the largest value in each table, so a single draw was treated differently from the training samples.
- The momentum index has the components and weights of the article: 0.40 investment, 0.35 growth, and 0.25 resilience.
- Capability and investment each have one reference for all scenarios. Version 1.0 divided different actors by different values.
- Capability, experience, and growth rates cannot be negative.
- The ensemble has the hyperparameters of the article.
- The scaler is fitted on the training samples only.
- The importances of each model are scaled to sum to 1 before they are averaged.
- The Monte Carlo simulation evaluates the scoring relation directly. Version 1.0 averaged the ensemble members without their weights.
- All results are written to `outputs/`.
- The scripts no longer stop on Windows when their output is sent to a file.

**Methods**

- Results are called shares and percentile intervals, not probabilities and confidence intervals.
- The decay rates and growth terms are settings of each scenario, and the Monte Carlo simulation can also sample them.
- Significance tests on simulated draws are replaced by the percentage of draws in which one scenario scores above another.
- `methods_verification.py` recomputes the weights and the weight tests published in the article. The checks written for the earlier manuscript are removed.
- `nested_cv.py` is optional and works on the samples of `scenario_ml_framework.py`.
- The number of scenarios is no longer fixed at four.

## Version 1.0 (December 2026)

First archived version.
