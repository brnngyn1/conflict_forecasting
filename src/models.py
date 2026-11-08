"""The three models under comparison plus the past-violence baseline.

Each entry is a factory returning an unfitted estimator with fit() and
predict_proba(), so the evaluation loop can treat them identically.
"""
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np

SEED = 42


class PastViolenceBaseline(BaseEstimator, ClassifierMixin):
    """Scores each country-month by its fatalities over the last 12 months.

    Not a probability, but thresholds are chosen on ranks, so it is
    evaluated exactly like the real models.
    """

    score_cols = ["sb_deaths_sum12_log", "is_deaths_sum12_log",
                  "ns_deaths_sum12_log", "os_deaths_sum12_log"]

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        score = X[self.score_cols].sum(axis=1).to_numpy()
        score = score / (score.max() + 1)  # squash into [0, 1)
        return np.column_stack([1 - score, score])


MODELS = {
    "baseline": PastViolenceBaseline,
    # Logit and MLP cannot take missing values (e.g. ACLED before 1997):
    # impute the median and add a was-missing indicator. Trees handle NaN.
    "logit": lambda: make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", C=0.1, max_iter=5000)),
    # Same histogram-based algorithm as LightGBM, without the OpenMP system
    # dependency. To use LightGBM instead: `brew install libomp`, then swap in
    # lightgbm.LGBMClassifier with matching settings.
    "gbt": lambda: HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=False, random_state=SEED),
    "mlp": lambda: make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3,
                      early_stopping=True, max_iter=500, random_state=SEED)),
}
