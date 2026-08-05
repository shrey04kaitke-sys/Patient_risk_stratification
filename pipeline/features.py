"""
features.py
PCA / Eigenvalue Analysis:
  - Identify principal risk factors via eigendecomposition
  - Visualise which vitals drive the most variance
  - Reduce 13-dim → k-dim for Bayesian input
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
N_COMPONENTS = 8   # 8 of 13 typically captures >90% variance

FEATURE_COLS = [
    "age", "heart_rate", "systolic_bp", "diastolic_bp", "temperature",
    "respiratory_rate", "spo2", "wbc", "creatinine", "lactate",
    "gcs_score", "glucose", "map"
]


def fit_pca(X: np.ndarray, n_components: int = N_COMPONENTS):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_scaled)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(pca,    os.path.join(MODELS_DIR, "pca.pkl"))
    explained = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"[PCA] {n_components} components explain {explained*100:.1f}% variance")
    return scaler, pca


def load_pca():
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    pca    = joblib.load(os.path.join(MODELS_DIR, "pca.pkl"))
    return scaler, pca


def transform(v: np.ndarray, scaler, pca) -> np.ndarray:
    return pca.transform(scaler.transform(v.reshape(1, -1))).flatten()


def get_top_risk_factors(pca, n_top: int = 5) -> list:
    """
    Returns features most strongly contributing to PC1 (primary risk axis).
    Uses absolute loadings from first eigenvector.
    """
    loadings = np.abs(pca.components_[0])
    top_idx = np.argsort(loadings)[::-1][:n_top]
    return [(FEATURE_COLS[i], float(loadings[i])) for i in top_idx]


def eigenvalue_info(pca) -> dict:
    return {
        "eigenvalues":      pca.explained_variance_.tolist(),
        "explained_ratios": pca.explained_variance_ratio_.tolist(),
        "cumulative":       pca.explained_variance_ratio_.cumsum().tolist(),
        "loadings":         pca.components_.tolist(),
        "n_components":     pca.n_components_,
    }
