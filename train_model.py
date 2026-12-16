"""Train an exploratory asthma-history classifier from NHANES 2021-2023 metals data.

This model is for educational/research demonstration only, not medical diagnosis.
"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             classification_report, confusion_matrix,
                             precision_recall_curve)

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "NHANES_2021_2023_Metals_Health_Merged.csv"
MODEL_PATH = BASE / "health_risk_pipeline.joblib"
FEATURES = ["RIDAGEYR", "RIAGENDR", "LBXBPB", "LBXBCD", "LBXTHG", "LBXBMN", "LBXBSE"]
NUMERIC = ["RIDAGEYR", "LBXBPB", "LBXBCD", "LBXTHG", "LBXBMN", "LBXBSE"]
CATEGORICAL = ["RIAGENDR"]


def main():
    df = pd.read_csv(DATA_PATH)
    df = df[df["MCQ010"].isin([1, 2])].copy()
    df["target"] = (df["MCQ010"] == 1).astype(int)
    X, y = df[FEATURES], df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=2,
            min_samples_split=5, class_weight="balanced", random_state=42,
            n_jobs=-1
        ))
    ])

    # Select threshold using out-of-fold probabilities from training data only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof_probs)
    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    best_idx = int(f1_values.argmax())
    threshold = float(thresholds[best_idx])

    pipeline.fit(X_train, y_train)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_preds_05 = (test_probs >= 0.5).astype(int)
    test_preds_opt = (test_probs >= threshold).astype(int)

    metrics = {
        "target": "MCQ010: ever told by a health professional that participant has asthma (1=yes, 2=no)",
        "rows_used": int(len(df)),
        "features": FEATURES,
        "threshold_selected_on_training_oof_only": threshold,
        "training_oof_best_f1": float(f1_values[best_idx]),
        "test_default_threshold_0_5": {
            "accuracy": float(accuracy_score(y_test, test_preds_05)),
            "precision_positive": float(precision_score(y_test, test_preds_05, zero_division=0)),
            "recall_positive": float(recall_score(y_test, test_preds_05, zero_division=0)),
            "f1_positive": float(f1_score(y_test, test_preds_05, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, test_probs)),
            "average_precision": float(average_precision_score(y_test, test_probs)),
            "confusion_matrix": confusion_matrix(y_test, test_preds_05).tolist(),
            "classification_report": classification_report(y_test, test_preds_05, output_dict=True, zero_division=0),
        },
        "test_oof_threshold": {
            "accuracy": float(accuracy_score(y_test, test_preds_opt)),
            "precision_positive": float(precision_score(y_test, test_preds_opt, zero_division=0)),
            "recall_positive": float(recall_score(y_test, test_preds_opt, zero_division=0)),
            "f1_positive": float(f1_score(y_test, test_preds_opt, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, test_preds_opt).tolist(),
            "classification_report": classification_report(y_test, test_preds_opt, output_dict=True, zero_division=0),
        },
        "limitations": [
            "This predicts self-reported/previous asthma diagnosis history, not current asthma or future disease.",
            "PM2.5 and PM10 are not included in the supplied merged dataset or this model.",
            "Predictive performance is weak and must not be used for clinical decisions.",
            "NHANES survey design/weights are not incorporated in this predictive pipeline."
        ]
    }

    # Refit final deployment pipeline on all eligible records after holding out the test set for evaluation.
    # Threshold remains the training-only OOF threshold selected above.
    pipeline.fit(X, y)
    joblib.dump({"model": pipeline, "threshold": threshold, "features": FEATURES}, MODEL_PATH)
    (BASE / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved: {MODEL_PATH}")

if __name__ == "__main__":
    main()
