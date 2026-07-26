"""
train_detector.py
------------------
Stage 1 of the pipeline: an unsupervised behavior-profiling model.

We use Isolation Forest because it does not require labeled attacks to learn
what "normal" looks like — critical given extreme class imbalance (attacks
are <1% of events) and because it degrades gracefully for cold-start
entities (an isolation-based score is still meaningful even with few trees
of history, unlike distance-based methods that need a populated neighborhood).

The model is trained on the FEATURE MATRIX ONLY (labels are dropped) so it
genuinely learns a behavioral baseline rather than memorizing the attack
taxonomy — that job belongs to Stage 2.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve

from preprocessing.feature_engineering import FEATURE_COLUMNS

MODEL_PATH = "models/saved/isolation_forest.joblib"
SCALER_PATH = "models/saved/scaler.joblib"


def train_detector(feat_df: pd.DataFrame, contamination=0.01):
    X = feat_df[FEATURE_COLUMNS].fillna(0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    return model, scaler


def score_anomalies(feat_df: pd.DataFrame, model, scaler):
    X = feat_df[FEATURE_COLUMNS].fillna(0).values
    X_scaled = scaler.transform(X)
    # decision_function: higher = more normal. Flip & normalize to 0-1 "anomaly_score"
    raw = model.decision_function(X_scaled)
    anomaly_score = (raw.max() - raw) / (raw.max() - raw.min() + 1e-9)
    is_anomaly = model.predict(X_scaled) == -1
    return anomaly_score, is_anomaly


def evaluate_detector(feat_df, anomaly_score):
    y_true = (feat_df["label"] != "normal").astype(int).values
    auc = roc_auc_score(y_true, anomaly_score)
    precisions, recalls, thresholds = precision_recall_curve(y_true, anomaly_score)
    return {"roc_auc": auc}


if __name__ == "__main__":
    feat_df = pd.read_parquet("data/features.parquet")
    model, scaler = train_detector(feat_df)
    anomaly_score, is_anomaly = score_anomalies(feat_df, model, scaler)
    feat_df["anomaly_score"] = anomaly_score
    feat_df["is_anomaly"] = is_anomaly
    metrics = evaluate_detector(feat_df, anomaly_score)
    print("Stage 1 (Isolation Forest) metrics:", metrics)
    print("Flagged", int(is_anomaly.sum()), "of", len(feat_df), "events as anomalous")
    feat_df.to_parquet("data/features_scored.parquet", index=False)
