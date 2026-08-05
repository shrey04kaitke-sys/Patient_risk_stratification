"""
train.py
Loads the real PhysioNet 2012 ICU dataset (run download_data.sh first)
and trains all models.
Run once: python train.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from pipeline.dataset     import build_patient_cohort, save_dataset, load_split
from pipeline.vitals      import build_feature_matrix, compute_population_stats
from pipeline.features    import fit_pca, transform, eigenvalue_info
from pipeline.bayesian    import fit_all
import joblib

MODELS_DIR = "models"


def evaluate(m_sep, m_read, m_mort, X_test_pca, df_test):
    from sklearn.metrics import classification_report, accuracy_score

    def report(model, y_true, name):
        preds = model.predict(X_test_pca)
        acc   = accuracy_score(y_true, preds)
        print(f"\n[{name}] Accuracy: {acc*100:.1f}%")
        print(classification_report(y_true, preds, target_names=["No", "Yes"], zero_division=0))

    report(m_sep,  df_test["sepsis_risk"].values,    "Sepsis Classifier")
    report(m_read, df_test["readmission"].values,     "Readmission Classifier")
    report(m_mort, df_test["mortality_risk"].values,  "Mortality Classifier")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("[Step 1] Loading real PhysioNet 2012 ICU cohort...")
    df = build_patient_cohort()
    save_dataset(df)

    df_train = load_split("train")
    df_test  = load_split("test")
    print(f"  Train: {len(df_train)} | Test: {len(df_test)}")

    print("\n[Step 2] Building feature matrix (Linear Algebra)...")
    X_train = build_feature_matrix(df_train)
    X_test  = build_feature_matrix(df_test)

    stats = compute_population_stats(X_train)
    joblib.dump(stats, os.path.join(MODELS_DIR, "pop_stats.pkl"))
    print(f"  Feature matrix: {X_train.shape}  (patients × vitals)")
    print(f"  Covariance matrix: {stats['cov'].shape}")

    print("\n[Step 3] PCA Eigenvalue Decomposition...")
    scaler, pca = fit_pca(X_train, n_components=8)
    info = eigenvalue_info(pca)
    print(f"  Eigenvalues: {[round(e, 2) for e in info['eigenvalues']]}")
    print(f"  Cumulative variance: {[round(c*100, 1) for c in info['cumulative']]}%")

    X_train_pca = np.array([transform(X_train[i], scaler, pca) for i in range(len(X_train))])
    X_test_pca  = np.array([transform(X_test[i],  scaler, pca) for i in range(len(X_test))])

    print("\n[Step 4] Training Bayesian Classifiers (Sepsis / Readmission / Mortality)...")
    m_sep, m_read, m_mort = fit_all(
        X_train_pca,
        df_train["sepsis_risk"].values,
        df_train["readmission"].values,
        df_train["mortality_risk"].values,
    )

    print("\n[Step 5] Evaluation...")
    evaluate(m_sep, m_read, m_mort, X_test_pca, df_test)

    print("\n✓ Training complete. Models saved to models/")
    print("  Run: streamlit run app.py")


if __name__ == "__main__":
    main()
