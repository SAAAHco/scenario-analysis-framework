# -*- coding: utf-8 -*-
"""
Monte Carlo Analysis Framework for Multi-Criteria Decision Analysis
===================================================================

A general framework that scores scenarios on four criteria (capability, momentum,
feasibility, and synergy) and propagates the uncertainty of the parameters with
Monte Carlo simulation. It needs no other file of this repository.

Composite score of a scenario:

    L = w1 * capability + w2 * momentum + w3 * feasibility + w4 * synergy

Each criterion is either given directly or computed from its components:

    momentum    = 0.40 * investment + 0.35 * growth + 0.25 * resilience
    feasibility = timeline * governance / (1 + ln(entities) * friction)
    synergy     = complementarity * integration / conflict

How to read the results:
- A share is the score of one scenario divided by the sum of all scores. It is a
  relative position within the model, not the probability that a scenario occurs.
- The intervals are percentiles of the simulated draws.
- Scenarios are compared by the share of draws in which one scores above another.
  Significance tests are not used: the number of draws is chosen by the user, so a
  p-value would measure that number and not the strength of the evidence.

To adapt the framework, edit:
1. MCDAConfig: scenarios and weights
2. ParameterConfig: parameters of each scenario and their uncertainty

Reference:
    Pappas K and Ashkanani Z (2026) The Northern Sea Route to 2035: maritime
    infrastructure, governance, and geopolitical competition in the Arctic.
    Front. Mar. Sci. 13:2016860. doi: 10.3389/fmars.2026.2016860

Authors: Konstantinos Pappas and Zainab Ashkanani
Version: 1.1
License: MIT
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Results go to outputs/ next to this file, or to the folder named in SAF_OUT
OUT_DIR = os.environ.get(
    "SAF_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))


# =============================================================================
# CONFIGURATION: REPLACE THE EXAMPLE VALUES WITH YOUR OWN
# =============================================================================

class MCDAConfig:
    """Scenarios, weights, and settings of the simulation."""

    SCENARIOS = ['Scenario A', 'Scenario B', 'Scenario C', 'Scenario D']

    # Criterion weights from an analytic hierarchy process (AHP). They must sum to 1.
    # methods_verification.py shows how to derive them from a comparison matrix.
    WEIGHTS = {
        'capability': 0.467,
        'momentum': 0.277,
        'feasibility': 0.160,
        'synergy': 0.096,
    }

    # Weights of the three components of the momentum criterion
    MOMENTUM_WEIGHTS = {'investment': 0.40, 'growth': 0.35, 'resilience': 0.25}

    N_ITERATIONS = 10000
    INTERVAL = (2.5, 97.5)      # percentiles of the uncertainty interval
    RANDOM_SEED = 42


class ParameterConfig:
    """
    Parameters of each scenario, on a scale from 0 to 1 unless noted.

    Structure of each entry:
        base:         central value
        uncertainty:  half-width of the range, as a fraction of the central value
        distribution: 'normal', 'uniform', 'triangular', 'beta', or 'fixed'
        confidence:   'high', 'medium', 'low', or 'very_low'; scales the range

    List either a criterion (momentum, feasibility, synergy) or all of its components.
    The entries for entities (number of decision-making bodies) and conflict (1 is
    neutral, lower values mean more conflict) can exceed 1.
    """

    PARAMETERS = {
        # Partnership
        'Scenario A': {
            'capability': {'base': 0.85, 'uncertainty': 0.05, 'distribution': 'normal', 'confidence': 'high'},
            'investment': {'base': 0.60, 'uncertainty': 0.10, 'distribution': 'normal', 'confidence': 'medium'},
            'growth': {'base': 0.75, 'uncertainty': 0.20, 'distribution': 'uniform', 'confidence': 'medium'},
            'resilience': {'base': 0.65, 'uncertainty': 0.15, 'distribution': 'uniform', 'confidence': 'low'},
            'timeline': {'base': 0.85, 'uncertainty': 0.15, 'distribution': 'triangular', 'confidence': 'medium'},
            'governance': {'base': 0.75, 'uncertainty': 0.10, 'distribution': 'normal', 'confidence': 'medium'},
            'friction': {'base': 0.10, 'uncertainty': 0.20, 'distribution': 'uniform', 'confidence': 'low'},
            'entities': {'base': 2, 'distribution': 'fixed'},
            'synergy': {'base': 0.80, 'uncertainty': 0.10, 'distribution': 'uniform', 'confidence': 'medium'},
        },
        # Dominance
        'Scenario B': {
            'capability': {'base': 1.00, 'uncertainty': 0.05, 'distribution': 'normal', 'confidence': 'high'},
            'momentum': {'base': 0.90, 'uncertainty': 0.10, 'distribution': 'normal', 'confidence': 'medium'},
            'timeline': {'base': 0.45, 'uncertainty': 0.10, 'distribution': 'triangular', 'confidence': 'medium'},
            'governance': {'base': 0.60, 'uncertainty': 0.10, 'distribution': 'normal', 'confidence': 'medium'},
            'friction': {'base': 0.30, 'uncertainty': 0.15, 'distribution': 'uniform', 'confidence': 'low'},
            'entities': {'base': 2, 'distribution': 'fixed'},
            'synergy': {'base': 0.80, 'uncertainty': 0.10, 'distribution': 'uniform', 'confidence': 'low'},
        },
        # Challenge
        'Scenario C': {
            'capability': {'base': 0.15, 'uncertainty': 0.15, 'distribution': 'normal', 'confidence': 'medium'},
            'momentum': {'base': 0.15, 'uncertainty': 0.20, 'distribution': 'uniform', 'confidence': 'low'},
            'feasibility': {'base': 0.05, 'uncertainty': 0.30, 'distribution': 'uniform', 'confidence': 'low'},
            'synergy': {'base': 0.10, 'uncertainty': 0.50, 'distribution': 'uniform', 'confidence': 'low'},
        },
        # Fragmentation
        'Scenario D': {
            'capability': {'base': 0.30, 'uncertainty': 0.20, 'distribution': 'uniform', 'confidence': 'low'},
            'momentum': {'base': 0.20, 'uncertainty': 0.20, 'distribution': 'uniform', 'confidence': 'low'},
            'feasibility': {'base': 0.30, 'uncertainty': 0.20, 'distribution': 'uniform', 'confidence': 'low'},
            'synergy': {'base': 0.00, 'distribution': 'fixed'},
        },
    }

    # Factor applied to the uncertainty of a parameter, by confidence in its value
    CONFIDENCE_FACTOR = {'high': 0.5, 'medium': 1.0, 'low': 1.5, 'very_low': 2.0}


# =============================================================================
# SIMULATION
# =============================================================================

class MonteCarloMCDA:
    """Monte Carlo simulation of the composite scores."""

    CRITERIA = ('capability', 'momentum', 'feasibility', 'synergy')

    def __init__(self, config=MCDAConfig, params=ParameterConfig):
        for name in ('WEIGHTS', 'MOMENTUM_WEIGHTS'):
            total = sum(getattr(config, name).values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"{name} must sum to 1, got {total:.4f}")
        missing = [s for s in config.SCENARIOS if s not in params.PARAMETERS]
        if missing:
            raise ValueError("ParameterConfig has no parameters for: " + ", ".join(missing))
        self.config = config
        self.params = params
        self.scenarios = list(config.SCENARIOS)
        self.weights = np.array([config.WEIGHTS[c] for c in self.CRITERIA])
        self.scores = None      # one row per draw, one column per scenario
        self.shares = None

    def sample_parameter(self, cfg, n, rng):
        """n draws of one parameter. Negative draws are set to zero."""
        base, dist = float(cfg['base']), cfg['distribution']
        if dist == 'fixed':
            return np.full(n, base)
        half = abs(base) * cfg['uncertainty'] * self.params.CONFIDENCE_FACTOR[cfg['confidence']]
        low, high = base - half, base + half
        if half == 0:
            values = np.full(n, base)
        elif dist == 'normal':
            values = rng.normal(base, half / 2, n)      # about 95% of draws fall in the range
        elif dist == 'uniform':
            values = rng.uniform(low, high, n)
        elif dist == 'triangular':
            values = rng.triangular(low, base, high, n)
        elif dist == 'beta':
            values = low + rng.beta(cfg.get('alpha', 2), cfg.get('beta', 2), n) * (high - low)
        else:
            raise ValueError(f"Unknown distribution '{dist}'")
        return np.maximum(values, 0)

    def criterion_scores(self, p):
        """
        Scores on the four criteria, from a dictionary of parameter values. A criterion
        that is not listed is computed from its components.
        """
        momentum, feasibility, synergy = p.get('momentum'), p.get('feasibility'), p.get('synergy')
        if momentum is None:
            momentum = sum(w * p[k] for k, w in self.config.MOMENTUM_WEIGHTS.items())
        if feasibility is None:
            feasibility = p['timeline'] * p['governance'] / (1 + np.log(p['entities']) * p['friction'])
        if synergy is None:
            synergy = p['complementarity'] * p['integration'] / p['conflict']
        return np.column_stack([p['capability'], momentum, feasibility, synergy])

    def central_criteria(self):
        """Criterion scores at the central values, one row per scenario."""
        return np.vstack([
            self.criterion_scores({k: float(v['base']) for k, v in self.params.PARAMETERS[s].items()})
            for s in self.scenarios])

    def run_simulation(self, n_iterations=None):
        """Draw all parameters, then compute the scores and the shares of every scenario."""
        n = n_iterations or self.config.N_ITERATIONS
        rng = np.random.default_rng(self.config.RANDOM_SEED)
        scores = {}
        for s in self.scenarios:
            draws = {k: self.sample_parameter(v, n, rng) for k, v in self.params.PARAMETERS[s].items()}
            scores[s] = self.criterion_scores(draws) @ self.weights
        self.scores = pd.DataFrame(scores)
        self.shares = self.scores.div(self.scores.sum(axis=1), axis=0)
        return self.shares

    def analyze_results(self):
        """Statistics of the shares in percent, one row per scenario."""
        self._require_results()
        low, high = self.config.INTERVAL
        x = 100 * self.shares
        first = self.scores.to_numpy().argmax(axis=1)
        return pd.DataFrame({
            'mean': x.mean(),
            'median': x.median(),
            'sd': x.std(ddof=0),
            'lower': x.quantile(low / 100),
            'upper': x.quantile(high / 100),
            'min': x.min(),
            'max': x.max(),
            'skewness': stats.skew(x.to_numpy()),
            'kurtosis': stats.kurtosis(x.to_numpy()),
            'mean_score': self.scores.mean(),
            'ranks_first_pct': [100 * float(np.mean(first == j)) for j in range(len(self.scenarios))],
        }).rename_axis('scenario')

    def pairwise_comparison(self):
        """Percentage of draws in which the scenario of the row scores above that of the column."""
        self._require_results()
        table = pd.DataFrame(index=self.scenarios, columns=self.scenarios, dtype=float)
        for a in self.scenarios:
            for b in self.scenarios:
                if a != b:
                    table.loc[a, b] = 100 * float((self.scores[a] > self.scores[b]).mean())
        return table.rename_axis('scenario')

    def _require_results(self):
        if self.shares is None:
            raise RuntimeError("Run the simulation first")


# =============================================================================
# FIGURES
# =============================================================================

def _colors(n):
    return plt.cm.Set2(np.arange(n) % 8)


def plot_distributions(engine, save_path):
    """Histogram and density of the shares of every scenario."""
    summary = engine.analyze_results()
    n = len(engine.scenarios)
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 4 * rows), squeeze=False)
    axes = axes.ravel()
    for ax, scenario, color in zip(axes, engine.scenarios, _colors(n)):
        values = 100 * engine.shares[scenario].to_numpy()
        s = summary.loc[scenario]
        ax.hist(values, bins=50, density=True, color=color, edgecolor='black', linewidth=0.4)
        if values.std() > 1e-9:
            grid = np.linspace(values.min(), values.max(), 200)
            ax.plot(grid, stats.gaussian_kde(values)(grid), color='black')
        ax.axvline(s['mean'], color='red', linestyle='--', label=f"Mean {s['mean']:.1f}%")
        ax.axvspan(s['lower'], s['upper'], color='lightgray', alpha=0.5, zorder=0, label=_interval_name(engine))
        ax.set_title(scenario, fontweight='bold')
        ax.set_xlabel('Normalized share (%)')
        ax.set_ylabel('Density')
        ax.legend(fontsize=9)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_summary_bar(engine, save_path):
    """Mean share of every scenario with its uncertainty interval."""
    summary = engine.analyze_results()
    mean = summary['mean'].to_numpy()
    errors = [mean - summary['lower'].to_numpy(), summary['upper'].to_numpy() - mean]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(engine.scenarios, mean, yerr=errors, capsize=7, color=_colors(len(mean)), edgecolor='black')
    for j, value in enumerate(mean):
        ax.text(j, summary['upper'].iloc[j] + 1, f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Normalized share (%)')
    ax.set_title(f'Mean share with {_interval_name(engine)}')
    ax.set_ylim(0, summary['upper'].max() * 1.2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def _interval_name(engine):
    low, high = engine.config.INTERVAL
    return f'{high - low:g}% interval'


# =============================================================================
# MAIN PROGRAM
# =============================================================================

def export_results(engine, output_path=None):
    """Write the draws, the statistics, the comparison, and the figures. Returns the folder."""
    out = output_path or os.path.join(OUT_DIR, "monte_carlo")
    os.makedirs(out, exist_ok=True)
    engine.shares.to_csv(os.path.join(out, 'shares.csv'), index=False)
    engine.scores.to_csv(os.path.join(out, 'scores.csv'), index=False)
    engine.analyze_results().to_csv(os.path.join(out, 'statistics.csv'))
    engine.pairwise_comparison().to_csv(os.path.join(out, 'pairwise_comparison.csv'))
    plot_distributions(engine, os.path.join(out, 'distributions.png'))
    plot_summary_bar(engine, os.path.join(out, 'summary.png'))
    return out


def main():
    plt.switch_backend('Agg')       # figures are written to files, not shown
    pd.set_option('display.width', 120, 'display.max_columns', 20)
    engine = MonteCarloMCDA()
    engine.run_simulation()
    print(f"Monte Carlo simulation with {len(engine.shares)} draws")
    print("\nNormalized shares (%), mean score, and percentage of draws ranked first")
    print(engine.analyze_results()[['mean', 'median', 'sd', 'lower', 'upper', 'mean_score', 'ranks_first_pct']]
          .round(3).to_string())
    print("\nPercentage of draws in which the scenario of the row scores above that of the column")
    print(engine.pairwise_comparison().round(1).to_string(na_rep='-'))
    print(f"\nTables and figures are in {export_results(engine)}")
    return engine


if __name__ == "__main__":
    main()
