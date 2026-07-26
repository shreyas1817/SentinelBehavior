"""
run.py
------
One-command pipeline: generate synthetic data -> engineer features ->
train statistical baseline -> train Stage 1 (Isolation Forest) ->
train sequence-transition model -> train Stage 2 (attack classifier) ->
compute explainable risk scores -> run concept-drift monitor -> save
everything the dashboard needs.

Usage:
    python run.py
"""

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from generator.inject_behaviors import generate_dataset
from preprocessing.feature_engineering import build_features, FEATURE_COLUMNS, CLASSIFIER_FEATURE_COLUMNS
from models.train_detector import train_detector, score_anomalies, evaluate_detector
from models.train_classifier import train_classifier, feature_importance
from models.baseline_profile import train_baseline_profile, score_baseline
from models.sequence_model import train_sequence_model, score_sequence_anomaly
from models.drift_monitor import population_drift_report, entity_drift_flags
from models.risk_engine import score_batch


def main():
    t0 = time.time()
    print("=" * 70)
    print("SentinelBehavior — end-to-end training pipeline")
    print("=" * 70)

    print("\n[1/9] Generating synthetic behavioral logs...")
    df = generate_dataset(n_entities=350, seed=42)
    df.to_csv("data/synthetic_logs.csv", index=False)
    print(f"      {len(df):,} events across {df['entity_id'].nunique()} entities")
    print(f"      Label distribution:\n{df['label'].value_counts().to_string()}")

    print("\n[2/9] Engineering behavioral features (causal, no leakage)...")
    feat_df, device_encoder = build_features(df)
    feat_df.to_parquet("data/features.parquet", index=False)
    joblib.dump(device_encoder, "models/saved/device_encoder.joblib")
    print(f"      {feat_df.shape[1]} columns, {len(FEATURE_COLUMNS)} model features")

    print("\n[3/9] Training statistical baseline profiler (deliverable #2)...")
    baseline_model = train_baseline_profile(feat_df)
    baseline_scores = score_baseline(feat_df, baseline_model)
    y_true = (feat_df.sort_values(["entity_id", "timestamp"])["label"] != "normal").astype(int).values
    baseline_auc = roc_auc_score(y_true, baseline_scores)
    joblib.dump(baseline_model, "models/saved/baseline_profile.joblib")
    print(f"      Statistical baseline ROC-AUC: {baseline_auc:.3f}")

    print("\n[4/9] Training Stage 1 — Isolation Forest behavior profiler...")
    # v2: contamination bumped 0.01 -> 0.015 to match slightly increased attack fraction
    detector, scaler = train_detector(feat_df, contamination=0.015)
    anomaly_score, is_anomaly = score_anomalies(feat_df, detector, scaler)
    feat_df["anomaly_score"] = anomaly_score
    feat_df["is_anomaly"] = is_anomaly
    metrics_stage1 = evaluate_detector(feat_df, anomaly_score)
    print(f"      ROC-AUC vs ground truth: {metrics_stage1['roc_auc']:.3f}  "
          f"(vs {baseline_auc:.3f} for the naive statistical baseline)")
    print(f"      Flagged {int(is_anomaly.sum()):,} / {len(feat_df):,} events ({100*is_anomaly.mean():.2f}%)")

    print("\n[5/9] Training sequence-aware resource-transition model...")
    seq_model = train_sequence_model(feat_df)
    sequence_anomaly_score = score_sequence_anomaly(feat_df, seq_model)
    # v2: attach to feat_df NOW so Stage 2 classifier can use it as a direct input feature
    feat_df["sequence_anomaly_score"] = sequence_anomaly_score
    joblib.dump(seq_model, "models/saved/sequence_model.joblib")
    seq_auc = roc_auc_score(y_true, sequence_anomaly_score)
    print(f"      Sequence-transition ROC-AUC (standalone signal): {seq_auc:.3f}")
    print("      Mean sequence anomaly — normal: "
          f"{sequence_anomaly_score[feat_df['label'] == 'normal'].mean():.3f} | "
          f"lateral_movement: {sequence_anomaly_score[feat_df['label'] == 'lateral_movement'].mean():.3f}")

    print("\n[6/9] Training Stage 2 — attack-type classifier...")
    # feat_df already has sequence_anomaly_score attached (done in step 5 above)
    clf, metrics_stage2 = train_classifier(feat_df)
    print(f"      Macro F1: {metrics_stage2['macro_f1']:.3f} | Weighted F1: {metrics_stage2['weighted_f1']:.3f}")
    print("      Per-class F1:")
    for label, stats in metrics_stage2["classification_report"].items():
        if isinstance(stats, dict) and label not in ("macro avg", "weighted avg"):
            print(f"        {label:28s} f1={stats['f1-score']:.3f}  support={stats['support']:.0f}")

    print("\n[7/9] Scoring full dataset with explainable risk engine...")
    use_cols = [c for c in CLASSIFIER_FEATURE_COLUMNS if c in feat_df.columns]
    X = feat_df[use_cols].fillna(0).to_numpy(dtype=float)
    predicted_labels = clf.predict(X)
    proba = clf.predict_proba(X)
    class_to_idx = {c: i for i, c in enumerate(clf.classes_)}
    predicted_confidence = np.array([proba[i, class_to_idx[predicted_labels[i]]] for i in range(len(X))])

    risk_df = score_batch(feat_df, anomaly_score, predicted_labels, predicted_confidence,
                           sequence_anomaly_score=sequence_anomaly_score)
    alerts = pd.concat([feat_df.reset_index(drop=True), risk_df.reset_index(drop=True)], axis=1)
    alerts.to_parquet("data/alerts.parquet", index=False)
    print(f"      Saved {len(alerts):,} scored rows to data/alerts.parquet")

    print("\n[8/9] Running concept-drift monitor (PSI)...")
    pop_drift = population_drift_report(feat_df)
    pop_drift.to_csv("reports/drift_population_report.csv", index=False)
    ent_drift = entity_drift_flags(feat_df)
    ent_drift.to_csv("reports/drift_entity_report.csv", index=False)
    n_drifted = int((ent_drift["status"] == "significant_drift").sum()) if len(ent_drift) else 0
    n_moderate = int((ent_drift["status"] == "moderate_drift").sum()) if len(ent_drift) else 0
    n_significant_features = int((pop_drift["status"] == "significant_drift").sum()) if len(pop_drift) else 0
    print(f"      Entity-level significant drift: {n_drifted} / {len(ent_drift)} entities "
          f"(+ {n_moderate} moderate)")
    print(f"      Population-level windows with significant feature drift: {n_significant_features}")

    print("\n[9/9] Saving evaluation report...")
    report = {
        "n_events": int(len(df)),
        "n_entities": int(df["entity_id"].nunique()),
        "label_distribution": df["label"].value_counts().to_dict(),
        "baseline_statistical_roc_auc": float(baseline_auc),
        "stage1_roc_auc": metrics_stage1["roc_auc"],
        "stage1_flag_rate": float(is_anomaly.mean()),
        "sequence_model_standalone_roc_auc": float(seq_auc),
        "stage2_macro_f1": metrics_stage2["macro_f1"],
        "stage2_macro_precision": metrics_stage2["macro_precision"],
        "stage2_macro_recall": metrics_stage2["macro_recall"],
        "stage2_weighted_f1": metrics_stage2["weighted_f1"],
        "stage2_weighted_precision": metrics_stage2["weighted_precision"],
        "stage2_weighted_recall": metrics_stage2["weighted_recall"],
        "stage2_per_class_f1": {
            k: v["f1-score"] for k, v in metrics_stage2["classification_report"].items() if isinstance(v, dict)
        },
        "top_features": [(f, float(imp)) for f, imp in feature_importance(clf, use_cols)],
        "drift_entities_flagged": n_drifted,
        "drift_entities_total": int(len(ent_drift)),
        "drift_significant_feature_windows": n_significant_features,
    }
    with open("reports/metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nDone in {time.time()-t0:.1f}s. Launch the dashboard with:")
    print("    streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
