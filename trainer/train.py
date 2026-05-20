"""
Container 1 — Trainer
=====================
Loads the colon cancer dataset, runs the full ML pipeline
(preprocessing → normalisation → feature selection → logistic regression),
saves the trained pipeline + label encoder to /shared_model/
"""

import os
import json
import time
import logging
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV
)
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, RFE
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [TRAINER]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH        = "/app/colon_cancer_dataset.csv"
SHARED_MODEL_DIR = "/shared_model"
MODEL_PATH       = os.path.join(SHARED_MODEL_DIR, "pipeline.joblib")
META_PATH        = os.path.join(SHARED_MODEL_DIR, "metadata.json")
READY_FLAG       = os.path.join(SHARED_MODEL_DIR, "model_ready.flag")

SEED             = 42
K_BEST           = 100
N_FINAL_FEATURES = 20
np.random.seed(SEED)


def main():
    log.info("=" * 55)
    log.info("  Colon Cancer — Model Training Pipeline")
    log.info("=" * 55)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    log.info("Loading dataset …")
    df = pd.read_csv(DATA_PATH)

    # Drop spurious index column (first col is a row counter)
    df = df.drop(columns=[df.columns[0]])
    log.info(f"  Shape after cleanup : {df.shape}")

    TARGET_COL = "Class"
    X = df.drop(columns=[TARGET_COL])
    y_raw = df[TARGET_COL]

    # ── 2. Label encoding ─────────────────────────────────────────────────────
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    log.info(f"  Classes : {list(le.classes_)}  →  {list(range(len(le.classes_)))}")

    # ── 3. Train / test split (stratified) ───────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    log.info(f"  Train : {X_train.shape[0]} samples  |  Test : {X_test.shape[0]} samples")

    # ── 4. Compute variance threshold on training set ────────────────────────
    scaler_tmp = StandardScaler()
    X_train_scaled_tmp = scaler_tmp.fit_transform(X_train)
    var_threshold = float(np.percentile(X_train_scaled_tmp.var(axis=0), 20))
    log.info(f"  Variance threshold (p20) : {var_threshold:.6f}")

    # ── 5. Build sklearn Pipeline ─────────────────────────────────────────────
    log.info("Building pipeline …")

    base_lr = LogisticRegression(
        solver="saga", max_iter=2000, random_state=SEED
    )

    pipeline = Pipeline([
        ("scaler",     StandardScaler()),
        ("var_filter", VarianceThreshold(threshold=var_threshold)),
        ("kbest",      SelectKBest(f_classif, k=K_BEST)),
        ("rfe",        RFE(estimator=base_lr,
                           n_features_to_select=N_FINAL_FEATURES,
                           step=5)),
        ("clf",        LogisticRegression(
                           solver="saga", max_iter=2000,
                           class_weight="balanced", random_state=SEED
                       )),
    ])

    # ── 6. Grid search for C and l1_ratio (elastic net via saga) ─────────────
    # l1_ratio=0 → Ridge (L2), l1_ratio=1 → Lasso (L1)
    log.info("Running GridSearchCV (l1_ratio × C) …")
    param_grid = {
        "clf__C"        : [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "clf__l1_ratio" : [0.0, 1.0],   # 0=L2, 1=L1
        "clf__penalty"  : ["elasticnet"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(
        pipeline, param_grid,
        cv=cv, scoring="roc_auc",
        n_jobs=-1, refit=True, verbose=0,
        error_score="raise",
    )
    gs.fit(X_train, y_train)

    best_pipeline = gs.best_estimator_
    log.info(f"  Best params  : {gs.best_params_}")
    log.info(f"  Best CV AUC  : {gs.best_score_:.4f}")

    # ── 7. Evaluate on held-out test set ─────────────────────────────────────
    log.info("Evaluating on test set …")
    y_pred      = best_pipeline.predict(X_test)
    y_pred_prob = best_pipeline.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_prob)
    report = classification_report(y_test, y_pred, target_names=le.classes_,
                                   output_dict=True)

    log.info(f"  Test Accuracy : {acc:.4f}")
    log.info(f"  Test ROC-AUC  : {auc:.4f}")
    log.info("\n" + classification_report(y_test, y_pred, target_names=le.classes_))

    # ── 8. Persist artefacts to shared volume ────────────────────────────────
    os.makedirs(SHARED_MODEL_DIR, exist_ok=True)

    # Save pipeline + label encoder together in one bundle
    bundle = {
        "pipeline"       : best_pipeline,
        "label_encoder"  : le,
        "feature_names"  : list(X.columns),
        "var_threshold"  : var_threshold,
    }
    joblib.dump(bundle, MODEL_PATH)
    log.info(f"  Pipeline saved → {MODEL_PATH}")

    # Save human-readable metadata
    metadata = {
        "best_params"       : gs.best_params_,
        "cv_roc_auc"        : round(gs.best_score_, 4),
        "test_accuracy"     : round(acc, 4),
        "test_roc_auc"      : round(auc, 4),
        "classes"           : list(le.classes_),
        "n_features_input"  : int(X.shape[1]),
        "n_features_selected": N_FINAL_FEATURES,
        "k_best"            : K_BEST,
        "train_samples"     : int(X_train.shape[0]),
        "test_samples"      : int(X_test.shape[0]),
        "classification_report": report,
    }
    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    log.info(f"  Metadata saved → {META_PATH}")

    # Write ready flag LAST so inference container doesn't load a partial file
    with open(READY_FLAG, "w") as f:
        f.write("ready")
    log.info(f"  Ready flag written → {READY_FLAG}")

    log.info("=" * 55)
    log.info("  Training complete. Container exiting.")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
