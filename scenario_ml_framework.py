# -*- coding: utf-8 -*-
"""
Scenario-Based Geopolitical Analysis: Machine Learning Ensemble Framework
=========================================================================

A general framework that scores scenarios with multi-criteria decision analysis
(MCDA), checks the scoring relation with a machine learning ensemble, and
propagates uncertainty with Monte Carlo simulation.

Steps:
1. Sample the input variables from the configured distributions
2. Score every scenario with the MCDA relation and normalize the scores to shares
3. Fit six machine learning algorithms to the samples and report held-out errors
4. Evaluate the relation at the baseline and in a Monte Carlo simulation: first
   with uncertain inputs, then with uncertain decay rates and growth terms as well
5. Write tables and figures to outputs/scenario_ml/

How to read the results:
- A share is the score of one scenario divided by the sum of all scores. It is a
  relative position within the model, not the probability that a scenario occurs.
- The training samples are simulated. A low held-out error shows that the ensemble
  has learned the relation. It is not evidence of accuracy in the real world.

To adapt the framework, edit:
1. ScenarioConfig: scenarios, weights, decay rates, and growth terms
2. BaselineParameters: input variables and their distributions
3. ScenarioPredictor.create_engineered_features and score_scenarios: scenario logic

Reference:
    Pappas K and Ashkanani Z (2026) The Northern Sea Route to 2035: maritime
    infrastructure, governance, and geopolitical competition in the Arctic.
    Front. Mar. Sci. 13:2016860. doi: 10.3389/fmars.2026.2016860

Authors: Konstantinos Pappas and Zainab Ashkanani
Version: 1.1
License: MIT
"""

import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# Optional ensemble members: a package that is not installed is skipped
try:
    import xgboost as xgb
except ImportError:
    xgb = None
    print("xgboost is not installed: the ensemble runs without it")

try:
    import lightgbm as lgb
except ImportError:
    lgb = None
    print("lightgbm is not installed: the ensemble runs without it")

try:
    import catboost as cb
except ImportError:
    cb = None
    print("catboost is not installed: the ensemble runs without it")

# LightGBM names the columns of an array itself, which triggers this harmless message
warnings.filterwarnings('ignore', message='X does not have valid feature names')

# Results go to outputs/ next to this file, or to the folder named in SAF_OUT
OUT_DIR = os.environ.get(
    "SAF_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))


# =============================================================================
# CONFIGURATION: REPLACE THE EXAMPLE VALUES WITH YOUR OWN
# =============================================================================

class ScenarioConfig:
    """Settings of the analysis."""

    # Scenarios. COLORS, DECAY, and GROWTH hold one value per scenario, in this order.
    SCENARIOS = ['Scenario A', 'Scenario B', 'Scenario C', 'Scenario D']
    COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

    # Temporal factor of each scenario: exp(-decay * t) * (1 + growth * t).
    # These rates are exploratory assumptions. The decay rates are informed by the
    # organizational learning literature and are not calibrated on observed data, so
    # the Monte Carlo simulation also samples them from the two ranges below.
    DECAY = [0.043, 0.043, 0.14, 0.14]    # per year
    GROWTH = [0.20, 0.15, 0.02, 0.10]     # per year
    DECAY_RANGE = (0.02, 0.30)
    GROWTH_RANGE = (0.00, 0.25)

    # Criterion weights from an analytic hierarchy process (AHP). They must sum to 1.
    # methods_verification.py shows how to derive them from a comparison matrix.
    MCDA_WEIGHTS = {
        'capability': 0.467,
        'momentum': 0.277,
        'feasibility': 0.160,
        'synergy': 0.096,
    }

    # Weights of the three components of the momentum criterion
    MOMENTUM_WEIGHTS = {'investment': 0.40, 'growth': 0.35, 'resilience': 0.25}

    # Fixed references that put the inputs on a common scale. They do not depend on
    # the sample, so a change in one actor cannot alter the score of another.
    REFERENCE = {'capability': 50.0, 'investment': 50.0, 'growth': 0.25}

    # Advantages assigned to the partnership (Scenario A). They are assumptions:
    # set both to 1 to see the ranking without them.
    PREMIUMS = {'capability': 1.2, 'synergy': 1.3}

    BASELINE_YEAR = 2025
    TARGET_YEAR = 2035

    N_SAMPLES = 5000            # simulated samples for the ensemble
    TEST_SIZE = 0.2             # held-out part of the samples
    MC_ITERATIONS = 10000       # Monte Carlo draws
    INTERVAL = (2.5, 97.5)      # percentiles of the uncertainty interval
    RANDOM_STATE = 42

    @classmethod
    def validate(cls):
        """Stop with a clear message if the settings do not fit together."""
        n = len(cls.SCENARIOS)
        if n < 2:
            raise ValueError("At least two scenarios are required")
        for name in ('COLORS', 'DECAY', 'GROWTH'):
            if len(getattr(cls, name)) != n:
                raise ValueError(f"{name} needs one value for each of the {n} scenarios")
        for name in ('MCDA_WEIGHTS', 'MOMENTUM_WEIGHTS'):
            total = sum(getattr(cls, name).values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"{name} must sum to 1, got {total:.4f}")


class BaselineParameters:
    """
    Input variables.

    Structure of each entry:
        'variable_name': {
            'baseline': float,      # current value
            'distribution': str,    # 'normal', 'lognormal', 'uniform', 'beta', 'triangular'
            'params': dict,         # normal, lognormal: mean, std; uniform: low, high;
                                    # beta: alpha, beta; triangular: low, mode, high
            'min': float,           # optional: lower values are set to this limit
            'max': float            # optional: higher values are set to this limit
        }
    """

    VARIABLES = {
        # Actor A
        'actor_a_capability': {
            'baseline': 40, 'distribution': 'normal', 'params': {'mean': 40, 'std': 5}, 'min': 0},
        'actor_a_investment': {
            'baseline': 15.0, 'distribution': 'lognormal', 'params': {'mean': 15, 'std': 3}},
        'actor_a_experience': {
            'baseline': 30, 'distribution': 'normal', 'params': {'mean': 30, 'std': 5}, 'min': 0},

        # Actor B
        'actor_b_capability': {
            'baseline': 10, 'distribution': 'normal', 'params': {'mean': 10, 'std': 2}, 'min': 0},
        'actor_b_investment': {
            'baseline': 20.0, 'distribution': 'lognormal', 'params': {'mean': 20, 'std': 4}},

        # Actor C
        'actor_c_capability': {
            'baseline': 5, 'distribution': 'normal', 'params': {'mean': 5, 'std': 2}, 'min': 0},
        'actor_c_investment': {
            'baseline': 5.0, 'distribution': 'uniform', 'params': {'low': 0, 'high': 30}},

        # Governance
        'governance_efficiency': {
            'baseline': 0.7, 'distribution': 'uniform', 'params': {'low': 0.3, 'high': 0.9}},
        'coordination_friction': {
            'baseline': 1.0, 'distribution': 'uniform', 'params': {'low': 0.2, 'high': 1.8}},

        # External conditions
        'external_pressure': {
            'baseline': 0.25, 'distribution': 'beta', 'params': {'alpha': 2, 'beta': 5}},
        'growth_rate': {
            'baseline': 0.15, 'distribution': 'normal', 'params': {'mean': 0.15, 'std': 0.03}, 'min': 0},

        # Partnership
        'cooperation_level': {
            'baseline': 0.75, 'distribution': 'beta', 'params': {'alpha': 4, 'beta': 2}},
        'strategic_alignment': {
            'baseline': 0.80, 'distribution': 'uniform', 'params': {'low': 0.5, 'high': 0.95}},

        # Technology
        'tech_disruption_prob': {
            'baseline': 0.10, 'distribution': 'uniform', 'params': {'low': 0, 'high': 0.25}},
        'tech_impact_multiplier': {
            'baseline': 1.2, 'distribution': 'lognormal', 'params': {'mean': 1.2, 'std': 0.3}},
    }

    @classmethod
    def get_baseline(cls):
        """Baseline values as a table with one row."""
        return pd.DataFrame([{name: float(v['baseline']) for name, v in cls.VARIABLES.items()}])


# =============================================================================
# FRAMEWORK
# =============================================================================

class ScenarioPredictor:
    """Scores scenarios, fits the ensemble, and runs the Monte Carlo simulation."""

    def __init__(self, config=ScenarioConfig, baseline=BaselineParameters, output_dir=None):
        config.validate()
        self.config = config
        self.baseline = baseline
        self.scenarios = list(config.SCENARIOS)
        self.weights = config.MCDA_WEIGHTS
        self.output_dir = output_dir or os.path.join(OUT_DIR, "scenario_ml")
        self.scaler = StandardScaler()
        self.feature_names = []
        self.models = {}
        self.ensemble_weights = {}

    # ------------------------------------------------------------------ inputs

    def generate_sample(self, n_samples, rng):
        """Draw n_samples values of every input variable from its distribution."""
        data = {}
        for name, cfg in self.baseline.VARIABLES.items():
            dist, p = cfg['distribution'], cfg['params']
            if dist == 'normal':
                values = rng.normal(p['mean'], p['std'], n_samples)
            elif dist == 'lognormal':
                # mean and std describe the variable itself, not its logarithm
                variance = np.log(1 + (p['std'] / p['mean']) ** 2)
                values = rng.lognormal(np.log(p['mean']) - variance / 2, np.sqrt(variance), n_samples)
            elif dist == 'uniform':
                values = rng.uniform(p['low'], p['high'], n_samples)
            elif dist == 'beta':
                values = rng.beta(p['alpha'], p['beta'], n_samples)
            elif dist == 'triangular':
                values = rng.triangular(p['low'], p['mode'], p['high'], n_samples)
            else:
                raise ValueError(f"Unknown distribution '{dist}' for variable '{name}'")
            data[name] = np.clip(values, cfg.get('min', -np.inf), cfg.get('max', np.inf))
        return pd.DataFrame(data)

    def create_engineered_features(self, df):
        """
        Add the features derived from the inputs. CUSTOMIZE for your domain.

        Every feature depends only on its own row and on fixed references, so one
        sample gives the same result alone or among thousands. One is added to each
        denominator that could be zero.
        """
        ref = self.config.REFERENCE
        w = self.config.MOMENTUM_WEIGHTS
        df = df.copy()
        df['capability_ratio_ab'] = df['actor_a_capability'] / (df['actor_b_capability'] + 1)
        df['capability_ratio_ac'] = df['actor_a_capability'] / (df['actor_c_capability'] + 1)
        df['total_investment'] = (df['actor_a_investment'] + df['actor_b_investment']
                                  + df['actor_c_investment'])
        df['investment_concentration'] = ((df['actor_a_investment'] + df['actor_b_investment'])
                                          / (df['total_investment'] + 1))
        df['resilience'] = 1 - df['external_pressure']
        df['momentum_index'] = (w['investment'] * df['actor_a_investment'] / ref['investment']
                                + w['growth'] * df['growth_rate'] / ref['growth']
                                + w['resilience'] * df['resilience'])
        df['feasibility_index'] = (df['governance_efficiency']
                                   / (1 + np.log(2) * df['coordination_friction']))
        df['synergy_index'] = df['cooperation_level'] * df['strategic_alignment']
        df['tech_disruption'] = df['tech_disruption_prob'] * df['tech_impact_multiplier']
        return df

    # ------------------------------------------------------------------ scoring relation

    def score_scenarios(self, df):
        """
        Score of every scenario before the temporal factor. CUSTOMIZE for your domain.

        Returns an array with one row per sample and one column per scenario, in the
        order of ScenarioConfig.SCENARIOS.
        """
        w = self.weights
        ref = self.config.REFERENCE
        premium = self.config.PREMIUMS
        capability_a = df['actor_a_capability'] / ref['capability']
        capability_c = df['actor_c_capability'] / ref['capability']
        investment_a = df['actor_a_investment'] / ref['investment']
        investment_c = df['actor_c_investment'] / ref['investment']

        # Scenario A: Actors A and B cooperate
        scenario_a = (w['capability'] * capability_a * premium['capability']
                      + w['momentum'] * df['momentum_index']
                      + w['feasibility'] * df['feasibility_index']
                      + w['synergy'] * df['synergy_index'] * premium['synergy']
                      ) * df['cooperation_level']

        # Scenario B: Actor A acts alone
        scenario_b = (w['capability'] * capability_a
                      + w['momentum'] * investment_a * df['resilience']
                      + w['feasibility'] * df['governance_efficiency']
                      + w['synergy'] * 0.1
                      ) * df['resilience']

        # Scenario C: fragmented competition
        scenario_c = 2 * (0.15 * df['coordination_friction']
                          + 0.10 * (1 - df['governance_efficiency'])
                          + 0.05 * (1 - df['cooperation_level']))

        # Scenario D: Actor C rises
        scenario_d = (w['capability'] * capability_c
                      + w['momentum'] * investment_c
                      + w['feasibility'] * 0.5
                      + w['synergy'] * 0.2
                      ) * (1 + df['tech_disruption'])

        return np.column_stack([scenario_a, scenario_b, scenario_c, scenario_d])

    def temporal_factor(self, decay=None, growth=None):
        """exp(-decay * t) * (1 + growth * t), with t the years from baseline to target."""
        t = self.config.TARGET_YEAR - self.config.BASELINE_YEAR
        decay = np.asarray(self.config.DECAY if decay is None else decay, dtype=float)
        growth = np.asarray(self.config.GROWTH if growth is None else growth, dtype=float)
        return np.exp(-decay * t) * (1 + growth * t)

    def evaluate(self, df, decay=None, growth=None):
        """
        Scores and normalized shares, computed directly from the relation.

        df must hold the engineered features. decay and growth replace the values of
        the configuration; they can have one row per sample.
        """
        static = self.score_scenarios(df)
        if static.shape[1] != len(self.scenarios):
            raise ValueError(f"score_scenarios returns {static.shape[1]} scores, "
                             f"but SCENARIOS lists {len(self.scenarios)}")
        scores = np.maximum(static * self.temporal_factor(decay, growth), 0)
        return scores, scores / scores.sum(axis=1, keepdims=True)

    def generate_training_data(self, n_samples=None):
        """Simulated samples: a table of features and an array of shares."""
        rng = np.random.default_rng(self.config.RANDOM_STATE)
        df = self.create_engineered_features(
            self.generate_sample(n_samples or self.config.N_SAMPLES, rng))
        _, shares = self.evaluate(df)
        self.feature_names = df.columns.tolist()
        return df, shares

    # ------------------------------------------------------------------ ensemble

    def build_members(self):
        """
        Untrained ensemble members. The algorithms and hyperparameters are those of
        the article (Supplementary Material S2): fixed in advance and not tuned.
        """
        seed = self.config.RANDOM_STATE
        members = {}
        if xgb is not None:
            members['XGBoost'] = lambda: xgb.XGBRegressor(
                n_estimators=500, max_depth=8, learning_rate=0.01, subsample=0.8,
                colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1,
                random_state=seed)
        if lgb is not None:
            members['LightGBM'] = lambda: lgb.LGBMRegressor(
                n_estimators=500, max_depth=8, learning_rate=0.01, num_leaves=31,
                colsample_bytree=0.8, subsample=0.8, subsample_freq=5,
                min_child_samples=20, random_state=seed, n_jobs=-1, verbose=-1)
        if cb is not None:
            members['CatBoost'] = lambda: cb.CatBoostRegressor(
                iterations=500, depth=8, learning_rate=0.01, loss_function='RMSE',
                random_seed=seed, verbose=False, allow_writing_files=False)
        members['RandomForest'] = lambda: RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_split=10, min_samples_leaf=5,
            max_features='sqrt', random_state=seed, n_jobs=-1)
        members['ExtraTrees'] = lambda: ExtraTreesRegressor(
            n_estimators=300, max_depth=12, min_samples_split=10,
            random_state=seed, n_jobs=-1)
        members['NeuralNetwork'] = lambda: MLPRegressor(
            hidden_layer_sizes=(256, 128, 64, 32), activation='relu', solver='adam',
            learning_rate='adaptive', max_iter=2000, early_stopping=True,
            validation_fraction=0.1, random_state=seed)
        return members

    def train_ensemble(self, X_train, y_train, X_test, y_test):
        """
        Fit all members and weight them by the inverse of their held-out error.

        Returns a table with the held-out error and the weight of every member, and
        the held-out shares predicted by the ensemble.
        """
        Z_train = self.scaler.fit_transform(np.asarray(X_train))
        Z_test = self.scaler.transform(np.asarray(X_test))
        self.models, errors = {}, {}
        for name, make in self.build_members().items():
            print(f"  Training {name}")
            if name == 'NeuralNetwork':     # one model for all scenarios
                self.models[name] = [make().fit(Z_train, y_train)]
            else:                           # one model per scenario
                self.models[name] = [make().fit(Z_train, y_train[:, j])
                                     for j in range(y_train.shape[1])]
            errors[name] = mean_squared_error(y_test, self._member_shares(name, Z_test))

        inverse = {name: 1 / (mse + 1e-6) for name, mse in errors.items()}
        self.ensemble_weights = {name: v / sum(inverse.values()) for name, v in inverse.items()}
        table = pd.DataFrame({'member': list(errors),
                              'held_out_mse': list(errors.values()),
                              'weight': list(self.ensemble_weights.values())})
        return table, self.predict_shares(X_test)

    def _member_shares(self, name, Z):
        """Shares predicted by one member for standardized features Z."""
        if name == 'NeuralNetwork':
            raw = self.models[name][0].predict(Z)
        else:
            raw = np.column_stack([model.predict(Z) for model in self.models[name]])
        raw = np.abs(raw)
        return raw / raw.sum(axis=1, keepdims=True)

    def predict_shares(self, X):
        """Shares predicted by the weighted ensemble, one row per sample."""
        if not self.models:
            raise RuntimeError("Train the ensemble first")
        Z = self.scaler.transform(np.asarray(X))
        shares = sum(weight * self._member_shares(name, Z)
                     for name, weight in self.ensemble_weights.items())
        return shares / shares.sum(axis=1, keepdims=True)

    def feature_importance(self):
        """
        Mean importance of each feature over the tree-based models. The importances of
        each model are first scaled to sum to 1, because the packages use different units.
        """
        rows = []
        for models in self.models.values():
            for model in models:
                values = np.asarray(getattr(model, 'feature_importances_', []), dtype=float)
                if values.sum() > 0:
                    rows.append(values / values.sum())
        return pd.Series(np.mean(rows, axis=0), index=self.feature_names,
                         name='importance').sort_values(ascending=False)

    # ------------------------------------------------------------------ uncertainty

    def run_monte_carlo(self, n_iterations=None, uncertain_rates=False):
        """
        Monte Carlo simulation by direct evaluation of the relation.

        uncertain_rates=False samples the inputs only. uncertain_rates=True also draws
        the decay rate and the growth term of every scenario from DECAY_RANGE and
        GROWTH_RANGE, independently. The inputs are the same in both cases.

        Returns the features, the scores, and the shares of all draws.
        """
        cfg = self.config
        n = n_iterations or cfg.MC_ITERATIONS
        df = self.create_engineered_features(
            self.generate_sample(n, np.random.default_rng([cfg.RANDOM_STATE, 1])))
        decay = growth = None
        if uncertain_rates:
            rng = np.random.default_rng([cfg.RANDOM_STATE, 2])
            decay = rng.uniform(*cfg.DECAY_RANGE, size=(n, len(self.scenarios)))
            growth = rng.uniform(*cfg.GROWTH_RANGE, size=(n, len(self.scenarios)))
        scores, shares = self.evaluate(df, decay, growth)
        return df, scores, shares

    def summarize(self, scores, shares):
        """Mean share, percentile interval, and share of draws in which each scenario ranks first."""
        low, high = self.config.INTERVAL
        first = scores.argmax(axis=1)
        return pd.DataFrame({
            'scenario': self.scenarios,
            'mean_share_pct': 100 * shares.mean(axis=0),
            'sd_pct': 100 * shares.std(axis=0),
            'lower_pct': 100 * np.percentile(shares, low, axis=0),
            'upper_pct': 100 * np.percentile(shares, high, axis=0),
            'mean_score': scores.mean(axis=0),
            'ranks_first_pct': [100 * float(np.mean(first == j)) for j in range(len(self.scenarios))],
        })


# =============================================================================
# FIGURES
# =============================================================================

def plot_baseline_shares(predictor, shares, save_path):
    """Bar chart of the shares at the baseline values."""
    fig, ax = plt.subplots(figsize=(8, 5))
    values = 100 * np.asarray(shares)
    bars = ax.bar(predictor.scenarios, values, color=predictor.config.COLORS, edgecolor='black')
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f'{value:.1f}%',
                ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Normalized share (%)')
    ax.set_title(f'Shares in {predictor.config.TARGET_YEAR} at the baseline values')
    ax.set_ylim(0, values.max() * 1.15)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_monte_carlo(predictor, layers, save_path):
    """Distribution of the shares: one row per scenario, one column per set of uncertain inputs."""
    n = len(predictor.scenarios)
    low, high = predictor.config.INTERVAL
    fig, axes = plt.subplots(n, len(layers), figsize=(5.5 * len(layers), 2.4 * n), squeeze=False)
    for col, (title, shares) in enumerate(layers.items()):
        for row, scenario in enumerate(predictor.scenarios):
            ax = axes[row][col]
            values = 100 * shares[:, row]
            ax.hist(values, bins=50, color=predictor.config.COLORS[row], edgecolor='black', linewidth=0.3)
            ax.axvline(values.mean(), color='black', linestyle='--', label=f'Mean {values.mean():.1f}%')
            for q, label in zip(np.percentile(values, [low, high]), (f'{high - low:g}% interval', None)):
                ax.axvline(q, color='red', linestyle=':', label=label)
            ax.set_ylabel(f'{scenario}\nDraws')
            ax.legend(fontsize=8)
            if row == 0:
                ax.set_title(title)
            if row == n - 1:
                ax.set_xlabel('Normalized share (%)')
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_feature_importance(importance, save_path, top_n=15):
    """Horizontal bar chart of the most important features."""
    top = importance.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color='steelblue', edgecolor='black')
    ax.set_xlabel('Mean importance in the tree-based models')
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


# =============================================================================
# MAIN PROGRAM
# =============================================================================

def main():
    plt.switch_backend('Agg')       # figures are written to files, not shown
    predictor = ScenarioPredictor()
    cfg = predictor.config
    out = predictor.output_dir
    os.makedirs(out, exist_ok=True)
    pd.set_option('display.width', 120, 'display.max_columns', 20)

    print("1. Simulated samples")
    df, shares = predictor.generate_training_data()
    print(f"  {len(df)} samples, {len(predictor.baseline.VARIABLES)} inputs, "
          f"{df.shape[1] - len(predictor.baseline.VARIABLES)} derived features")

    print("\n2. Machine learning ensemble (surrogate check)")
    X_train, X_test, y_train, y_test = train_test_split(
        df.to_numpy(), shares, test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_STATE)
    members, predicted = predictor.train_ensemble(X_train, y_train, X_test, y_test)
    print(members.to_string(index=False))
    print(f"  Ensemble on held-out samples: MSE {mean_squared_error(y_test, predicted):.2e}, "
          f"mean absolute error {100 * mean_absolute_error(y_test, predicted):.2f} percentage points")

    print("\n3. Baseline values")
    base = predictor.create_engineered_features(predictor.baseline.get_baseline())
    score, share = predictor.evaluate(base)
    baseline = pd.DataFrame({
        'scenario': predictor.scenarios,
        'score': score[0],
        'share_pct': 100 * share[0],
        'share_from_ensemble_pct': 100 * predictor.predict_shares(base)[0]})
    print(baseline.round(3).to_string(index=False))

    print(f"\n4. Monte Carlo simulation ({cfg.MC_ITERATIONS} draws)")
    layers, summaries = {}, []
    for label, uncertain_rates in (("Inputs uncertain", False),
                                   ("Inputs, decay rates, and growth terms uncertain", True)):
        _, mc_scores, mc_shares = predictor.run_monte_carlo(uncertain_rates=uncertain_rates)
        table = predictor.summarize(mc_scores, mc_shares)
        print(f"  {label}")
        print(table.round(3).to_string(index=False))
        table.insert(0, 'uncertain', label)
        layers[label] = mc_shares
        summaries.append(table)

    print("\n5. Results")
    importance = predictor.feature_importance()
    share_columns = ['share_' + s.replace(' ', '_') for s in predictor.scenarios]
    training = pd.concat([df, pd.DataFrame(shares, columns=share_columns)], axis=1)
    training.to_csv(os.path.join(out, 'training_data.csv'), index=False)
    members.to_csv(os.path.join(out, 'ensemble_members.csv'), index=False)
    baseline.to_csv(os.path.join(out, 'baseline_shares.csv'), index=False)
    pd.concat(summaries).to_csv(os.path.join(out, 'monte_carlo_summary.csv'), index=False)
    for name, mc_shares in zip(('monte_carlo_inputs.csv', 'monte_carlo_inputs_and_rates.csv'), layers.values()):
        pd.DataFrame(mc_shares, columns=share_columns).to_csv(os.path.join(out, name), index=False)
    importance.rename_axis('feature').to_csv(os.path.join(out, 'feature_importance.csv'))
    settings = {name: getattr(cfg, name) for name in dir(cfg) if name.isupper()}
    with open(os.path.join(out, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=2)
    plot_baseline_shares(predictor, share[0], os.path.join(out, 'baseline_shares.png'))
    plot_monte_carlo(predictor, layers, os.path.join(out, 'monte_carlo.png'))
    plot_feature_importance(importance, os.path.join(out, 'feature_importance.png'))
    print(f"  Tables and figures are in {out}")
    return predictor


if __name__ == "__main__":
    main()
