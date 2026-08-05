# 🏥 ICU Patient Risk Stratification — Clinical Bayesian Decision Support System

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

> ⚠️ **Disclaimer:** This is an academic/portfolio project, not a certified medical device. It is not intended for real clinical diagnosis or patient care decisions.

## What This Does
End-to-end patient risk pipeline using 13 clinical vitals/labs:

| Stage | Technique | File |
|---|---|---|
| **1. Vitals Vectorisation** | R¹³ feature vector, Z-score, Mahalanobis | `pipeline/vitals.py` |
| **2. PCA / Eigenvalues** | Principal risk factors, scree plot | `pipeline/features.py` |
| **3. FOL + NEWS2** | Backward chaining, SIRS, ICU rules | `pipeline/logic_engine.py` |
| **4. Bayesian Network** | P(sepsis), P(readmission), P(mortality) | `pipeline/bayesian.py` |

---

## Dataset — Real ICU Patient Records
Uses the **PhysioNet/Computing in Cardiology Challenge 2012** dataset ("Predicting Mortality of ICU Patients") — **4,000 real adult ICU stays**, openly available with no credentialing required (unlike MIMIC-III/IV).

| Label | Source |
|---|---|
| **13 vitals/labs** (age, HR, BP, temp, RR, SpO₂, WBC, creatinine, lactate, GCS, glucose, MAP) | Real measurements, median-aggregated per stay |
| **mortality_risk** | Real ground-truth in-hospital death outcome |
| **sepsis_risk / readmission / risk_level** | No ground truth exists in this dataset for these — derived by running the project's own NEWS2 + SIRS FOL rule engine (`pipeline/logic_engine.py`) over each patient's real vitals, the same rules the live app uses at inference time |

Source: [physionet.org/content/challenge-2012](https://physionet.org/content/challenge-2012/1.0.0/)

---

## Setup & Run

```bash
# 1. Install
pip install -r requirements.txt

# 2. Download the real PhysioNet dataset (~34 MB, no login required)
bash download_data.sh

# 3. Train (parses real records + trains models)
python train.py

# 4. Launch app
streamlit run app.py
```
Open http://localhost:8501

---

## FOL Rules (Prolog)

```prolog
% SIRS Criteria
sirs_criteria_met(P, N) :-  % N ≥ 2 → sepsis suspected
    ...

% Sepsis Detection
sepsis_suspected(P) :-
    sirs_criteria_met(P, N), N >= 2,
    (vital(P, wbc, W), W > 11.0 ; vital(P, temperature, T), T > 38.0).

% ICU Admission Policy Rule
requires_icu(P) :-
    (septic_shock_suspected(P) ;
     respiratory_failure_risk(P) ;
     (vital(P, gcs_score, G), G < 9) ;
     hemodynamic_instability(P)).

% Readmission Risk
high_readmission_risk(P) :-
    acute_kidney_injury(P), vital(P, age, A), A > 65.
```
Full rules: `knowledge_base/risk_rules.pl`

---

## Architecture

```
Patient Vitals (13 features)
           │
           ▼
┌─────────────────────────────┐
│  Stage 1: Linear Algebra    │
│  x⃗ ∈ R¹³                   │
│  Z-score normalization      │
│  Mahalanobis distance       │
│  Covariance matrix Σ        │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  Stage 2: PCA               │
│  Σ = VΛVᵀ eigendecompose    │
│  Top 8 principal components │
│  Scree plot + loadings      │
└─────────┬─────────┬─────────┘
          │         │
          ▼         ▼
┌──────────────┐  ┌─────────────────────────┐
│  Stage 3     │  │  Stage 4: Bayesian       │
│  NEWS2 score │  │  GaussianNB × 3          │
│  SIRS rules  │  │  P(sepsis | x⃗)           │
│  FOL chain   │  │  P(readmission | x⃗)      │
│  ICU policy  │  │  P(mortality | x⃗)        │
└──────┬───────┘  └───────────┬─────────────┘
       │                      │
       └──────────┬───────────┘
                  ▼
        Risk Level + 3 Bayesian Scores
        ICU flag + Inference Trace
```

---

## Project Structure
```
patient_risk_ai/
├── app.py                      # Streamlit UI
├── train.py                    # Dataset loading + model training
├── download_data.sh            # Fetches real PhysioNet 2012 ICU data
├── pipeline/
│   ├── dataset.py              # Real data parser + FOL-derived labels
│   ├── vitals.py               # Stage 1: Linear algebra
│   ├── features.py             # Stage 2: PCA
│   ├── logic_engine.py         # Stage 3: FOL + NEWS2
│   └── bayesian.py             # Stage 4: Bayesian scoring
├── knowledge_base/
│   └── risk_rules.pl           # Prolog knowledge base
├── data/                       # Downloaded + generated (git-ignored)
├── models/                     # Saved after training (git-ignored)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Limitations
- Vitals are median-aggregated over each ICU stay into a single snapshot vector, not modeled as a true time series.
- Sepsis, readmission, and risk-level labels are rule-derived (NEWS2/SIRS), not clinician-adjudicated ground truth — only in-hospital mortality has a real outcome label.
- Trained on Set A only (4,000 stays); PhysioNet's held-out Sets B/C are not used for evaluation here.

## License
MIT — see [LICENSE](LICENSE).
