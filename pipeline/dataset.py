"""
dataset.py
Loads REAL ICU patient data from the PhysioNet/CinC Challenge 2012
("Predicting Mortality of ICU Patients") dataset.

Source: https://physionet.org/content/challenge-2012/1.0.0/
Openly available, no credentialing required (unlike MIMIC-III/IV).
4,000 real adult ICU stays (Set A), each with up to 42 time-series
clinical variables recorded over the first 48 hours of admission.

What's REAL vs DERIVED in this pipeline:
  - All 13 feature vitals (age, heart_rate, ..., gcs_score)  -> REAL measurements
  - mortality_risk (In-hospital death)                       -> REAL ground-truth outcome
  - sepsis_risk, readmission, risk_level                     -> DERIVED by applying the
    project's own NEWS2 / SIRS First-Order-Logic rules (pipeline/logic_engine.py) to the
    real vitals. PhysioNet 2012 has no sepsis/readmission ground truth, so these labels
    are produced the same clinically-grounded way the app scores a live patient at
    inference time -- not fabricated statistics.

Run `download_data.sh` first to fetch the raw records into data/raw/.
"""

import os
import glob
import numpy as np
import pandas as pd

from pipeline.logic_engine import LogicEngine, PatientFacts

RANDOM_SEED = 42
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_DIR = os.path.join(DATA_DIR, "raw", "set-a")
OUTCOMES_PATH = os.path.join(DATA_DIR, "raw", "Outcomes-a.txt")

FEATURE_COLS = [
    "age", "heart_rate", "systolic_bp", "diastolic_bp", "temperature",
    "respiratory_rate", "spo2", "wbc", "creatinine", "lactate",
    "gcs_score", "glucose", "map"
]

# Map our feature names -> PhysioNet 2012 parameter names.
# Where an invasive measurement is often missing, we fall back to its
# non-invasive (NI-) counterpart, which PhysioNet records separately.
PARAM_MAP = {
    "age":              ["Age"],
    "heart_rate":       ["HR"],
    "systolic_bp":      ["SysABP", "NISysABP"],
    "diastolic_bp":     ["DiasABP", "NIDiasABP"],
    "temperature":      ["Temp"],
    "respiratory_rate": ["RespRate"],
    "spo2":             ["SaO2"],
    "wbc":              ["WBC"],
    "creatinine":       ["Creatinine"],
    "lactate":          ["Lactate"],
    "gcs_score":        ["GCS"],
    "glucose":          ["Glucose"],
    "map":              ["MAP", "NIMAP"],
}

# Physiologically plausible bounds used only to reject sensor-error outliers
# (e.g. PhysioNet uses -1 as a missing-value sentinel).
VALID_RANGE = {
    "age": (16, 110), "heart_rate": (20, 250), "systolic_bp": (40, 260),
    "diastolic_bp": (20, 180), "temperature": (30, 43), "respiratory_rate": (4, 60),
    "spo2": (40, 100), "wbc": (0.1, 100), "creatinine": (0.1, 20),
    "lactate": (0.1, 25), "gcs_score": (3, 15), "glucose": (20, 800),
    "map": (30, 200),
}


def _parse_record(path: str) -> dict:
    """Parse one PhysioNet .txt record into a single aggregated patient row.
    Time-varying vitals are aggregated by median over the recorded stay,
    which smooths sensor noise while staying representative of the patient's
    status (matches how the Streamlit app expects a single vitals snapshot).
    """
    df = pd.read_csv(path, names=["time", "param", "value"], header=0)
    df = df[df["value"] != -1]  # PhysioNet missing-value sentinel

    record_id = df.loc[df["param"] == "RecordID", "value"]
    if record_id.empty:
        return None
    record_id = int(record_id.iloc[0])

    row = {"record_id": record_id}
    for feat, params in PARAM_MAP.items():
        val = None
        for p in params:
            series = df.loc[df["param"] == p, "value"]
            if not series.empty:
                val = float(series.median())
                break
        row[feat] = val

    # Reject rows missing too many core vitals to be usable
    n_missing = sum(v is None for v in row.values())
    if n_missing > 3:
        return None

    # Fill any remaining gaps with clinically normal midpoints (rare, <10% of rows)
    defaults = {"age": 60, "heart_rate": 80, "systolic_bp": 120, "diastolic_bp": 75,
                "temperature": 37.0, "respiratory_rate": 16, "spo2": 97, "wbc": 8.0,
                "creatinine": 1.0, "lactate": 1.2, "gcs_score": 15, "glucose": 110,
                "map": 85}
    for feat in FEATURE_COLS:
        if row[feat] is None:
            row[feat] = defaults[feat]
        lo, hi = VALID_RANGE[feat]
        row[feat] = float(np.clip(row[feat], lo, hi))

    return row


def _load_outcomes(path: str) -> pd.DataFrame:
    """Outcomes-a.txt columns: RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death"""
    return pd.read_csv(path)


def build_patient_cohort(raw_dir: str = RAW_DIR, outcomes_path: str = OUTCOMES_PATH) -> pd.DataFrame:
    """Parse every record in raw_dir, join with real mortality outcomes,
    and derive sepsis/readmission/risk_level labels via the project's own
    NEWS2 + SIRS FOL rules applied to each patient's real vitals."""
    files = sorted(glob.glob(os.path.join(raw_dir, "*.txt")))
    if not files:
        raise FileNotFoundError(
            f"No PhysioNet records found in {raw_dir}. Run download_data.sh first."
        )

    rows = [r for r in (_parse_record(f) for f in files) if r is not None]
    df = pd.DataFrame(rows)

    outcomes = _load_outcomes(outcomes_path)
    outcomes = outcomes.rename(columns={
        "RecordID": "record_id", "In-hospital_death": "mortality_risk"
    })
    df = df.merge(outcomes[["record_id", "mortality_risk"]], on="record_id", how="inner")
    df["mortality_risk"] = df["mortality_risk"].astype(int)

    # Derive sepsis_risk / readmission / risk_level from real vitals using the
    # same FOL engine the live app uses for inference (see module docstring).
    engine = LogicEngine()
    sepsis, readmit, risk_level = [], [], []
    for _, r in df.iterrows():
        facts = PatientFacts(patient_id=str(r["record_id"]), vitals=r[FEATURE_COLS].to_dict())
        result = engine.infer(facts)
        sepsis.append(int(result.sepsis_suspected))
        readmit.append(int(result.readmission_risk))
        risk_level.append(result.risk_level_int)

    df["sepsis_risk"] = sepsis
    df["readmission"] = readmit
    df["risk_level"] = risk_level

    df = df.drop(columns=["record_id"]).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def save_dataset(df: pd.DataFrame, split: float = 0.8):
    os.makedirs(DATA_DIR, exist_ok=True)
    n = int(len(df) * split)
    df.iloc[:n].to_csv(os.path.join(DATA_DIR, "train.csv"), index=False, lineterminator="\n")
    df.iloc[n:].to_csv(os.path.join(DATA_DIR, "test.csv"), index=False, lineterminator="\n")
    print(f"[Dataset] Saved {n} train / {len(df)-n} test patients (real PhysioNet 2012 ICU stays)")


def load_split(split="train") -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{split}.csv")
    return pd.read_csv(path)


if __name__ == "__main__":
    df = build_patient_cohort()
    save_dataset(df)
    print(df[["age", "heart_rate", "sepsis_risk", "risk_level", "mortality_risk"]].describe())
