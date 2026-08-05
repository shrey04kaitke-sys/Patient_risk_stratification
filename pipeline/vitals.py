"""
vitals.py
Linear Algebra Stage:
  - Represent each patient as a feature vector in R^13
  - Z-score normalization (centering + scaling)
  - Vector distance metrics for patient similarity
  - Population covariance matrix computation
"""

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "age", "heart_rate", "systolic_bp", "diastolic_bp", "temperature",
    "respiratory_rate", "spo2", "wbc", "creatinine", "lactate",
    "gcs_score", "glucose", "map"
]

# Clinical reference ranges for NEWS2-compatible display
REFERENCE_RANGES = {
    "age":              (18,   90,   "years"),
    "heart_rate":       (60,   100,  "bpm"),
    "systolic_bp":      (100,  140,  "mmHg"),
    "diastolic_bp":     (60,   90,   "mmHg"),
    "temperature":      (36.1, 38.0, "°C"),
    "respiratory_rate": (12,   20,   "breaths/min"),
    "spo2":             (95,   100,  "%"),
    "wbc":              (4.5,  11.0, "×10³/µL"),
    "creatinine":       (0.6,  1.2,  "mg/dL"),
    "lactate":          (0.5,  2.0,  "mmol/L"),
    "gcs_score":        (13,   15,   "points"),
    "glucose":          (70,   140,  "mg/dL"),
    "map":              (70,   100,  "mmHg"),
}

FEATURE_DISPLAY = {
    "age":              "Age",
    "heart_rate":       "Heart Rate",
    "systolic_bp":      "Systolic BP",
    "diastolic_bp":     "Diastolic BP",
    "temperature":      "Temperature",
    "respiratory_rate": "Respiratory Rate",
    "spo2":             "SpO₂",
    "wbc":              "WBC Count",
    "creatinine":       "Creatinine",
    "lactate":          "Lactate",
    "gcs_score":        "GCS Score",
    "glucose":          "Glucose",
    "map":              "Mean Arterial Pressure",
}


def patient_to_vector(patient: dict) -> np.ndarray:
    """Convert patient dict → R^13 feature vector."""
    return np.array([float(patient[f]) for f in FEATURE_COLS])


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Convert DataFrame → (n_patients × 13) matrix."""
    return df[FEATURE_COLS].values.astype(np.float64)


def compute_population_stats(X: np.ndarray) -> dict:
    """
    Compute population-level linear algebra quantities.
    Returns mean vector, std vector, covariance matrix.
    """
    mu = X.mean(axis=0)          # mean vector ∈ R^13
    sigma = X.std(axis=0)        # std vector  ∈ R^13
    cov = np.cov(X.T)            # covariance matrix ∈ R^{13×13}
    return {"mean": mu, "std": sigma, "cov": cov}


def z_normalize(X: np.ndarray, stats: dict) -> np.ndarray:
    """Z-score normalization: x̂ = (x − μ) / σ"""
    return (X - stats["mean"]) / (stats["std"] + 1e-8)


def normalize_single(v: np.ndarray, stats: dict) -> np.ndarray:
    return (v - stats["mean"]) / (stats["std"] + 1e-8)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Cosine similarity between two patient vectors."""
    num = np.dot(v1, v2)
    den = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
    return float(num / den)


def mahalanobis_distance(v: np.ndarray, stats: dict) -> float:
    """
    Mahalanobis distance from population mean.
    High value = anomalous patient (outlier risk).
    d = sqrt((x-μ)^T Σ^{-1} (x-μ))
    """
    diff = v - stats["mean"]
    cov_inv = np.linalg.pinv(stats["cov"])   # pseudo-inverse for stability
    return float(np.sqrt(diff @ cov_inv @ diff))


def flag_abnormal(patient: dict) -> dict:
    """Flag each vital as normal / abnormal based on reference ranges."""
    flags = {}
    for feat, (lo, hi, unit) in REFERENCE_RANGES.items():
        val = patient.get(feat, None)
        if val is None:
            flags[feat] = "unknown"
        elif feat == "gcs_score":
            flags[feat] = "normal" if val >= lo else "abnormal"
        elif feat == "spo2":
            flags[feat] = "normal" if val >= lo else "abnormal"
        elif feat == "systolic_bp":
            flags[feat] = "normal" if lo <= val <= hi else ("low" if val < lo else "high")
        else:
            flags[feat] = "normal" if lo <= val <= hi else ("low" if val < lo else "high")
    return flags
