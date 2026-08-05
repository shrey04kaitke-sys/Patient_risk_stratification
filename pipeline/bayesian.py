"""
bayesian.py
Bayesian Networks for Patient Risk:
  - Three calibrated classifiers:
      • sepsis_risk
      • readmission_risk
      • mortality_risk
  - Uses GaussianNB on PCA-reduced vitals vectors
  - Platt scaling for probability calibration
"""

import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
import joblib
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def _train_one(X: np.ndarray, y: np.ndarray, name: str):
    gnb = GaussianNB()
    if len(np.unique(y)) < 2:
        # Edge case: only one class in data
        gnb.fit(X, y)
        return gnb
    cal = CalibratedClassifierCV(gnb, method="sigmoid", cv=3)
    cal.fit(X, y)
    joblib.dump(cal, os.path.join(MODELS_DIR, f"bayes_{name}.pkl"))
    return cal


def fit_all(X: np.ndarray, y_sepsis: np.ndarray, y_readmit: np.ndarray, y_mort: np.ndarray):
    os.makedirs(MODELS_DIR, exist_ok=True)
    m_sep  = _train_one(X, y_sepsis,  "sepsis")
    m_read = _train_one(X, y_readmit, "readmission")
    m_mort = _train_one(X, y_mort,    "mortality")
    print(f"[Bayes] Trained 3 classifiers on {len(X)} patients")
    return m_sep, m_read, m_mort


def load_all():
    m_sep  = joblib.load(os.path.join(MODELS_DIR, "bayes_sepsis.pkl"))
    m_read = joblib.load(os.path.join(MODELS_DIR, "bayes_readmission.pkl"))
    m_mort = joblib.load(os.path.join(MODELS_DIR, "bayes_mortality.pkl"))
    return m_sep, m_read, m_mort


def predict_risks(pca_vec: np.ndarray, m_sep, m_read, m_mort) -> dict:
    v = pca_vec.reshape(1, -1)

    def prob(model, vec):
        proba = model.predict_proba(vec).flatten()
        classes = model.classes_
        # probability of positive class (1)
        for i, c in enumerate(classes):
            if c == 1:
                return float(proba[i])
        return float(proba[-1])

    return {
        "sepsis":      prob(m_sep,  v),
        "readmission": prob(m_read, v),
        "mortality":   prob(m_mort, v),
    }


def risk_label(p: float) -> str:
    if p >= 0.75: return "Very High"
    if p >= 0.50: return "High"
    if p >= 0.25: return "Moderate"
    return "Low"


def risk_color(p: float) -> str:
    if p >= 0.75: return "#f85149"
    if p >= 0.50: return "#f0883e"
    if p >= 0.25: return "#e3b341"
    return "#3fb950"
