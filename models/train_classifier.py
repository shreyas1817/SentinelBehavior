"""
train_classifier.py
--------------------
Stage 2 of the pipeline: given an event already flagged as anomalous by
Stage 1, classify WHICH attack pattern it matches.

Extreme class imbalance handling:
  - class_weight="balanced_subsample" reweights the loss so rare attack
    types (e.g. device_spoofing, 6 rows) are not drowned out by "normal".
  - Stratified train/test split preserves the (tiny) minority proportions
    in both splits so evaluation is meaningful.
  - We report macro-averaged F1 (treats every class equally) alongside
    weighted F1, since accuracy alone is meaningless under this imbalance.

v2 improvements (targeting lateral_movement & insider_drift F1):
  - Switched from FEATURE_COLUMNS to CLASSIFIER_FEATURE_COLUMNS, which
    adds sequence_anomaly_score (Markov transition model output) as a direct
    classifier input — the strongest single signal for lateral movement.
  - Tuned hyperparameters: n_estimators 400→600 (reduces variance on rare
    classes), max_depth 14→20 (allows deeper, more specific splits),
    min_samples_leaf=1 (allows tighter leaves for tiny minority classes).
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

from preprocessing.feature_engineering import FEATURE_COLUMNS, CLASSIFIER_FEATURE_COLUMNS

MODEL_PATH = "models/saved/attack_classifier.joblib"
LABEL_ENCODER_PATH = "models/saved/label_classes.joblib"


def train_classifier(feat_df: pd.DataFrame):
    # Use extended feature set: base features + sequence_anomaly_score (Markov model output).
    # sequence_anomaly_score must already be a column in feat_df (set in run.py step 5
    # before this function is called).
    use_cols = [c for c in CLASSIFIER_FEATURE_COLUMNS if c in feat_df.columns]
    X = feat_df[use_cols].fillna(0).to_numpy(dtype=float)
    y = feat_df["label"].astype(str).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=600,        # more trees => lower variance on rare minority classes
        max_depth=20,            # deeper trees => can learn tighter minority-class boundaries
        min_samples_leaf=1,      # allow specific leaf nodes for tiny classes
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    macro_precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(list(clf.classes_), LABEL_ENCODER_PATH)

    return clf, {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "classes": list(clf.classes_),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
    }


def feature_importance(clf, use_cols=None):
    cols = use_cols if use_cols is not None else FEATURE_COLUMNS
    return sorted(zip(cols, clf.feature_importances_), key=lambda x: -x[1])


if __name__ == "__main__":
    feat_df = pd.read_parquet("data/features.parquet")
    clf, metrics = train_classifier(feat_df)
    use_cols = [c for c in CLASSIFIER_FEATURE_COLUMNS if c in feat_df.columns]
    print(f"Macro F1: {metrics['macro_f1']:.3f} | Weighted F1: {metrics['weighted_f1']:.3f}")
    print("Per-class F1:")
    for label, stats in metrics["classification_report"].items():
        if isinstance(stats, dict):
            print(f"  {label:28s} f1={stats['f1-score']:.3f}  support={stats['support']:.0f}")
    print("\nTop feature importances:")
    for feat, imp in feature_importance(clf, use_cols)[:10]:
        print(f"  {feat:28s} {imp:.3f}")
